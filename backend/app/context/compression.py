import asyncio
import os

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import (
    DocumentCompressorPipeline,
    EmbeddingsFilter,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .retriever import SearchAPIRetriever


class ContextCompressor:
    def __init__(
        self,
        documents,
        embeddings,
        max_results=5,
        **kwargs,
    ):
        self.max_results = max_results
        self.documents = documents
        self.kwargs = kwargs
        self.embeddings = embeddings
        self.similarity_threshold = os.environ.get("SIMILARITY_THRESHOLD", 0.5)

    def __get_contextual_retriever(self):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=4000, chunk_overlap=100, separators="\n\n"
        )
        relevance_filter = EmbeddingsFilter(
            embeddings=self.embeddings, similarity_threshold=self.similarity_threshold
        )
        pipeline_compressor = DocumentCompressorPipeline(
            transformers=[splitter, relevance_filter]
        )
        base_retriever = SearchAPIRetriever(pages=self.documents)
        contextual_retriever = ContextualCompressionRetriever(
            base_compressor=pipeline_compressor, base_retriever=base_retriever
        )
        return contextual_retriever

    async def async_get_context(self, query, max_results=10):
        retriever = self.__get_contextual_retriever()

        relevant_docs = await asyncio.to_thread(
            retriever.invoke,
            query,
        )
        return relevant_docs[:max_results]
