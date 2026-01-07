import asyncio
import json
import os
from datetime import datetime

from agents import RunContextWrapper, function_tool
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from lxml import etree
from tavily import TavilyClient

from ...context.compression import ContextCompressor
from ...source_processor.pmc import search_pmc_article
from ..embedding.embedding_factory import EmbeddingsFactory
from ..vector_store.chroma import ChromaVectorStore
from .agent import UserInfo

load_dotenv()

PRIORITY_DOMAIN = [
    "pubmed.ncbi.nlm.nih.gov",
]

tavily_client = TavilyClient()

embeddings = EmbeddingsFactory.create()


class SearchHistoryManager:
    """Manages a set of URLs that have already been processed."""

    def __init__(self):
        self._processed_urls = set()

    def is_processed(self, url: str) -> bool:
        return url in self._processed_urls

    def add_url(self, url: str):
        if url:
            self._processed_urls.add(url)

    def get_count(self):
        return len(self._processed_urls)


async def clean_scientific_text(chunks: list[str], model_name: str = "gpt-4.1"):
    print("Cleaning scientific text chunks...")
    llm = ChatOpenAI(model=model_name, temperature=0)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a professional scientific editor. Your task is to clean and rewrite "
                    "the provided text to improve flow and readability.\n\n"
                    "STRICT RULES:\n"
                    "1. REMOVE all citation brackets like [1, 2], (Smith et al., 2020).\n"
                    "2. REMOVE figure/table references like 'see Fig 1' or 'Table 2'.\n"
                    "3. FIX word spacing and XML artifacts (e.g., 'thecell' -> 'the cell').\n"
                    "4. DO NOT summarize. Keep the full technical detail and professional tone.\n"
                    "5. Return ONLY the cleaned text."
                ),
            ),
            ("human", "{text}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    input_data = [{"text": chunk} for chunk in chunks]
    cleaned_contents = await chain.abatch(input_data)

    return cleaned_contents


@function_tool
async def internal_search(ctx: RunContextWrapper[UserInfo], query: str):
    """This tool is designed to search and retrieve information from a proprietary, internal knowledge base stored in a vector database"""
    user_id = ctx.context.user_id
    vector_store = ChromaVectorStore(
        collection_name="kb_" + str(user_id),
        embedding_function=embeddings,
    )
    threshold: float = 0.5
    top_k: int = 5

    retrieved_docs_with_score = vector_store.similarity_search_with_score(
        query, k=top_k
    )
    filtered_docs = [
        doc for doc, score in retrieved_docs_with_score if score < threshold
    ]

    grouped_docs = {}
    for doc in filtered_docs:
        document_id = doc.metadata.get("document_id")
        if not document_id:
            document_id = id(doc)

        if document_id not in grouped_docs:
            grouped_docs[document_id] = {
                "metadata": doc.metadata,
                "page_contents": [],
                "file_path": doc.metadata.get("file_path"),
            }
        grouped_docs[document_id]["page_contents"].append(doc.page_content)

    serialized_docs = []
    unique_file_paths = set()
    for i, (doc_id, data) in enumerate(grouped_docs.items()):
        metadata_items = [
            f"{k}: {v}"
            for k, v in data["metadata"].items()
            if k in ["file_name", "reference", "abstract"]
        ]
        serialized_metadata = ";\n".join(metadata_items)
        joined_content = "\n\n".join(data["page_contents"])

        serialized_docs.append(
            f"[internal_citation:{i + 1}]\nSource: {serialized_metadata}\nContent: {joined_content}"
        )
        if data["file_path"]:
            unique_file_paths.add(data["file_path"])

    print("*" * 100)
    print(list(unique_file_paths))
    return {
        "context": "\n\n".join(serialized_docs),
        "file_path": list(unique_file_paths),
    }


@function_tool
async def external_search(query: str):
    """Search external information to help answer a query."""
    history_manager = SearchHistoryManager()

    tavily_response = tavily_client.search(
        query=query,
        max_results=5,
        include_raw_content=True,
        # include_domains=PRIORITY_DOMAIN,
    )

    documents = tavily_response.get("results", [])

    documents_to_compress = []

    for doc in documents:
        if doc.get("raw_content"):
            url = doc.get("url")
            if url and not history_manager.is_processed(url):
                history_manager.add_url(url)
                documents_to_compress.append(doc)

    if not documents_to_compress:
        return "I can't search"

    compressor = ContextCompressor(
        documents=documents_to_compress, embeddings=embeddings, max_results=5
    )
    compressed_context = await compressor.async_get_context(query=query)
    formatted_context = "\n\n".join(
        (
            f"[external_citation:{i + 1}]\nSource: {doc.metadata}\nContent: {doc.page_content}"
        )
        for i, doc in enumerate(compressed_context)
    )
    return formatted_context


@function_tool
async def pmc_search(query: str):
    """Search external articles from PubMed Central (PMC)"""
    results = await search_pmc_article(query=query, max_results=2)
    if isinstance(results, str):
        return {"context": f"No results or error: {results}", "file_path": []}
    formatted_results = []
    context = ""
    documents_to_compress = []
    for i, record in enumerate(results):
        pmc_id = record.get("ArticleIds", {}).get("pmcid", "N/A")
        doi = record.get("DOI", "N/A")
        title = record.get("Title", "N/A")
        abstract = record.get("Abstract", "N/A")
        authors = record.get("AuthorList", [])
        authors = ", ".join(authors) if authors else "N/A"

        metadata_items = [
            f"DOI: {doi}",
            f"Title: {title}",
            f"Authors: {authors}",
        ]
        metadata_str = ", ".join(metadata_items)

        full_text = record.get("full_text_xml") or record.get("xml_content") or ""
        parser = etree.XMLParser(recover=True)
        root = etree.fromstring(full_text, parser)

        full_text = "".join(root.xpath("//text()"))
        if not full_text:
            formatted_results.append(
                f"[PMC Article {i + 1}]\n{metadata_str}\nContent: Full text not available."
            )
            continue

        documents = [
            {
                "raw_content": full_text,
                "title": title,
                "url": f"{pmc_id}",
            }
        ]

        documents_to_compress.extend(documents)

    compressor = ContextCompressor(
        documents=documents_to_compress, embeddings=embeddings, max_results=5
    )

    try:
        compressed_chunks = await compressor.async_get_context(
            query=query, max_results=10
        )
    except Exception as e:
        return {"context": f"Error during compression: {str(e)}", "metadata": []}
    visualize_metadata = []
    for i, res in enumerate(results):
        pmc_id = res.get("ArticleIds", {}).get("pmcid", "N/A")
        doi = res.get("DOI", "N/A")
        title = res.get("Title", "N/A")
        authors = res.get("AuthorList", [])
        authors = ", ".join(authors) if authors else "N/A"

        metadata_items = [
            f"Authors: {authors}",
            f"Title: {title}",
            f"DOI: {doi}",
        ]
        metadata_str = "\n".join(metadata_items)
        article_header = f"[PMC Article {i + 1}]\n{metadata_str}"

        cleaned_text_chunks = await clean_scientific_text(
            [
                chunk.page_content
                for chunk in compressed_chunks
                if chunk.metadata.get("source") == pmc_id
            ],
            model_name="gpt-4.1",
        )

        formatted_results.append(
            article_header
            + "\n"
            + "\n\n".join(f"Content: {content}" for content in cleaned_text_chunks)
        )
        # chunk_entries = []
        # for j, doc in enumerate(compressed_chunks):
        #     if doc.metadata.get("source") == pmc_id:
        #         chunk_entries.append(f"Content: {doc.page_content}")
        # if chunk_entries:
        #     formatted_results.append(article_header + "\n" + "\n\n".join(chunk_entries))
        # else:
        #     formatted_results.append(
        #         f"[PMC Article {i + 1}]\n{metadata_str}\nContent: No relevant content found after compression."
        #     )

        visualize_metadata.append(
            {
                "pmc_id": pmc_id,
                "doi": doi,
                "title": title,
                "authors": authors,
                "journal": res.get("FullJournalName", "N/A"),
                "year": res.get("PubDate", "N/A"),
                "abstract": res.get("Abstract", "N/A"),
                "keywords": [],
                "citation_count": res.get("citation_count"),
                "journal_impact_2yr": res.get("journal_impact_2yr"),
                "subjects": res.get("subjects", []),
                "n_subjects": len(res.get("subjects", [])),
                "chunks": "\n\n------------------------------------------\n\n".join(
                    cleaned_text_chunks
                ),
            }
        )

    context = "\n\n".join(formatted_results)
    return {"context": context, "metadata": visualize_metadata}


if __name__ == "__main__":
    import asyncio

    out = asyncio.run(pmc_search("EEG fMRI resting state networks"))
    context = out.get("metadata")[0].get("chunks")
    print(context)
    # with open("pmc_context.txt", "w", encoding="utf-8") as f:
    #     f.write(context)
    # print("Done")
