import asyncio  # Import asyncio
import hashlib
import logging
import os
import re
from typing import Dict, List, NamedTuple, Optional, Tuple

from langchain_community.document_loaders import (
    Docx2txtLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document as LangchainDocument
from langchain_text_splitters import CharacterTextSplitter
from pydantic import BaseModel

from .chunk_record import ChunkRecord
from .embedding.embedding_factory import EmbeddingsFactory
from .info_extractor import extract_info_vision
from .pdf_parser import pdf2md
from .vector_store.chroma import ChromaVectorStore

logger = logging.getLogger(__name__)


def _parse_year(date_str: str) -> str:
    if not date_str:
        return "n.d."  # "no date"
    match = re.search(r"\b(19|20)\d{2}\b", date_str)
    if match:
        return match.group(0)
    return "n.d."


def _format_title_sentence_case(title: str) -> str:
    if not title:
        return ""
    # This is a simple method, does not handle proper nouns
    return title.capitalize()


def _format_doi_url(doi: str) -> str:
    if not doi:
        return ""
    if doi.startswith("http"):
        return doi
    return f"https://doi.org/{doi.strip()}"


def _parse_volume_issue_page(vip_str: str) -> tuple:
    if not vip_str:
        return None, None, None

    vol, iss, page = None, None, None

    # Extract Volume (e.g., "Vol. 42", "Volume 15")
    vol_match = re.search(r"vol(?:ume)?\.?\s*(\d+)", vip_str, re.IGNORECASE)
    if vol_match:
        vol = vol_match.group(1)

    # Extract Issue (e.g., "Issue 1", "No. 2", "(1)")
    iss_match = re.search(
        r"iss(?:ue)?\.?\s*(\d+)|no\.?\s*(\d+)", vip_str, re.IGNORECASE
    )
    if iss_match:
        iss = iss_match.group(1) or iss_match.group(2)
    else:
        # Try finding format (1)
        iss_match_paren = re.search(r"\((\d+)\)", vip_str)
        if iss_match_paren:
            iss = iss_match_paren.group(1)

    # Extract Page (e.g., "pp. 25-37", "p. 102")
    page_match = re.search(r"p(?:p)?\.?\s*(\d+[\-–]\d+|\d+)", vip_str, re.IGNORECASE)
    if page_match:
        page = page_match.group(1)

    return vol, iss, page


def generate_apa_citation(meta) -> str:
    authors = meta["authors"] if meta["authors"] else "N/A"

    year = _parse_year(meta["publication_date"])

    title = _format_title_sentence_case(meta["title"])

    journal = meta["journal_name"] or ""

    vol, iss, page = _parse_volume_issue_page(meta["volume_issue_page"])

    doi_url = _format_doi_url(meta["doi"])

    apa_entry = f"{authors}. ({year}). {title}."

    if journal:
        journal_part = f"{journal.strip()}"

        if vol:
            journal_part += f", {vol}"

        if iss:
            journal_part += f"({iss})"

        if page:
            journal_part += f", {page}."
        else:
            journal_part += "."

        apa_entry += journal_part

    if doi_url:
        apa_entry += f" {doi_url}"

    return apa_entry.strip()


class BatchProcessSummary(NamedTuple):
    """Structure returned to summarize batch processing results."""

    successful_docs: List[int]
    failed_docs: List[Tuple[int, str]]  # (document_id, error_message)


class UploadResult(BaseModel):
    file_path: str
    file_name: str
    file_size: int
    content_type: str
    file_hash: str


class TextChunk(BaseModel):
    content: str
    metadata: Optional[Dict] = None


class PreviewResult(BaseModel):
    chunks: List[TextChunk]
    total_chunks: int
    reference: str
    abstract: str


async def process_single_document(
    file_path: str,
    file_name: str,
    kb_id: int,
    document_id: int,
    vector_store: ChromaVectorStore,
    chunk_manager: ChunkRecord,
) -> None:
    """Process document and store in vector database with incremental updates"""

    try:
        preview_result = await preview_document(file_path)

        # Get existing chunk hashes for this file
        existing_hashes = chunk_manager.list_chunks(file_name)

        # Prepare new chunks
        new_chunks = []
        current_hashes = set()
        documents_to_update = []
        for chunk in preview_result.chunks:
            # Calculate chunk hash
            chunk_hash = hashlib.sha256(
                (chunk.content + str(chunk.metadata)).encode()
            ).hexdigest()
            current_hashes.add(chunk_hash)

            # Skip if chunk hasn't changed
            if chunk_hash in existing_hashes:
                continue

            # Create unique ID for the chunk
            chunk_id = hashlib.sha256(
                f"{kb_id}:{file_name}:{chunk_hash}".encode()
            ).hexdigest()

            # Prepare chunk record
            # Prepare metadata
            metadata = {
                **chunk.metadata,
                "chunk_id": chunk_id,
                "file_name": file_name,
                "kb_id": kb_id,
                "file_path": file_path,
                "document_id": document_id,
                "reference": preview_result.reference,
                "abstract": preview_result.abstract,
            }

            new_chunks.append(
                {
                    "id": chunk_id,
                    "kb_id": kb_id,
                    "document_id": document_id,
                    "file_name": file_name,
                    "reference": preview_result.reference,
                    "abstract": preview_result.abstract,
                    "metadata": metadata,
                    "hash": chunk_hash,
                }
            )

            # Prepare document for vector store
            # page_content = f"Tile: {title}\nAuthors: {authors}\n Publication Date: {publication_date}\nContent:\n{chunk.content}"
            doc = LangchainDocument(page_content=chunk.content, metadata=metadata)
            documents_to_update.append(doc)

        # Add new chunks to database and vector store
        if new_chunks:
            logger.info(f"Adding {len(new_chunks)} new/updated chunks for {file_name}")
            chunk_manager.add_chunks(new_chunks)
            vector_store.add_documents(documents_to_update)

        # Delete removed chunks
        chunks_to_delete = chunk_manager.get_deleted_chunks(current_hashes, file_name)
        if chunks_to_delete:
            logger.info(
                f"Removing {len(chunks_to_delete)} deleted chunks for {file_name}"
            )
            chunk_manager.delete_chunks(chunks_to_delete)
            vector_store.delete(chunks_to_delete)

        logger.info(f"Document processing completed successfully for {file_name}")

    except Exception as e:
        logger.error(f"Error processing document {file_name}: {str(e)}")
        raise


async def process_documents(
    file_paths: List[str], file_names: List[str], kb_id: int, document_ids: List[int]
) -> BatchProcessSummary:
    if not (len(file_paths) == len(file_names) == len(document_ids)):
        error_msg = f"Mismatched input lengths: {len(file_paths)} paths, {len(file_names)} names, {len(document_ids)} IDs."
        logger.error(error_msg)
        raise ValueError(error_msg)

    if not file_paths:
        logger.info("No files to process.")
        return BatchProcessSummary(successful_docs=[], failed_docs=[])

    try:
        logger.info("Initializing OpenAI embeddings...")
        embeddings = EmbeddingsFactory.create()

        logger.info(f"Initializing vector store with collection: kb_{kb_id}")
        vector_store = ChromaVectorStore(
            collection_name=f"kb_{kb_id}",
            embedding_function=embeddings,
        )

        # Initialize chunk record manager
        chunk_manager = ChunkRecord(kb_id)
    except Exception as e:
        logger.error(f"Failed to initialize shared resources for kb_{kb_id}: {e}")
        raise

    tasks = []
    for path, name, doc_id in zip(file_paths, file_names, document_ids):
        tasks.append(
            process_single_document(
                file_path=path,
                file_name=name,
                kb_id=kb_id,
                document_id=doc_id,
                vector_store=vector_store,
                chunk_manager=chunk_manager,
            )
        )

    logger.info(
        f"Starting asynchronous processing of {len(tasks)} files for kb_id {kb_id}..."
    )

    results = await asyncio.gather(*tasks, return_exceptions=True)

    successful_docs = []
    failed_docs = []

    for (path, name, doc_id), result in zip(
        zip(file_paths, file_names, document_ids), results
    ):
        if isinstance(result, Exception):
            error_str = str(result)
            logger.error(
                f"Failed to process file '{name}' ({path}) for document_id {doc_id}: {error_str}"
            )
            failed_docs.append((doc_id, error_str))
        else:
            logger.info(
                f"Successfully processed file '{name}' ({path}) for document_id {doc_id}."
            )
            successful_docs.append(doc_id)

    if failed_docs:
        logger.warning(
            f"Asynchronous processing batch for kb_id {kb_id} completed with {len(failed_docs)} errors."
        )
    else:
        logger.info(
            f"Asynchronous processing batch for kb_id {kb_id} completed successfully."
        )

    return BatchProcessSummary(successful_docs=successful_docs, failed_docs=failed_docs)


async def preview_document(file_path: str) -> PreviewResult:
    """Step 2: Generate preview chunks"""

    logger.info("Extracting file content info...")
    extracted_file_content_info = extract_info_vision(file_path)
    if extracted_file_content_info:
        extracted_file_content_info = extracted_file_content_info.model_dump()
        if (
            not extracted_file_content_info.get("title")
            or not extracted_file_content_info.get("authors")
            or not extracted_file_content_info.get("abstract")
        ):
            raise ValueError(
                "Extracted metadata must include at least title and authors."
            )
    else:
        raise ValueError("Failed to extract file content info.")

    logger.info("Done extracting file content info.")

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    try:
        # Select appropriate loader
        if ext == ".pdf":
            documents = pdf2md(file_path)
            documents = [LangchainDocument(page_content=documents, metadata={})]
        else:
            if ext == ".docx":
                loader = Docx2txtLoader(file_path)
            elif ext == ".md":
                loader = UnstructuredMarkdownLoader(file_path)
            else:  # Default to text loader
                loader = TextLoader(file_path)

            # Load and split the document
            documents = loader.load()

        text_splitter = CharacterTextSplitter(
            separator="\n\n",
            chunk_size=4000,
            is_separator_regex=False,
        )

        chunks = text_splitter.split_documents(documents)

        # Convert to preview format
        preview_chunks = [
            TextChunk(content=chunk.page_content, metadata=chunk.metadata)
            for chunk in chunks
        ]

        return PreviewResult(
            chunks=preview_chunks,
            total_chunks=len(chunks),
            # metadata=extracted_file_content_info,
            reference=generate_apa_citation(extracted_file_content_info),
            abstract=extracted_file_content_info.get("abstract", ""),
        )

    except Exception as e:
        logger.error(f"Failed to process in for file {file_path}: {str(e)}")
        raise
    # finally:
    #     pass


if __name__ == "__main__":
    import os

    folder_path = "/Users/an/Downloads/Publications-2"

    pdf_files = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            pdf_files.append(filename)

    print("PDF files in the directory are:")
    for pdf_file in pdf_files:
        print(pdf_file)
