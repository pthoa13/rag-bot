from typing import Any, List

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from settings.config import settings

from .base import BaseVectorStore


class ChromaVectorStore(BaseVectorStore):
    """Chroma vector store implementation"""

    def __init__(self, collection_name: str, embedding_function: Embeddings, **kwargs):
        """Initialize Chroma vector store"""
        try:
            chroma_client = chromadb.HttpClient(
                host=settings.CHROMA_DB_HOST,
                port=settings.CHROMA_DB_PORT,
            )
            persist_directory = None
        except ValueError:
            print("Chroma server running in memory")
            persist_directory = "./chroma_langchain_db"
            chroma_client = None

        self._store = Chroma(
            client=chroma_client,
            collection_name=collection_name,
            embedding_function=embedding_function,
            persist_directory=persist_directory,
        )

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to Chroma"""
        self._store.add_documents(documents)

    def delete(self, ids: List[str]) -> None:
        """Delete documents from Chroma"""
        self._store.delete(ids)

    def delete_by_metadata(self, where_filter: dict) -> None:
        """
        Delete documents from Chroma based on a metadata filter.
        (e.g., where_filter={"document_id": 123})
        """
        try:
            collection = self._store._collection
            chunks = collection.get(where=where_filter)
            ids_to_delete = chunks.get("ids")

            if ids_to_delete:
                self.delete(ids=ids_to_delete)
        except Exception as e:
            raise

    def as_retriever(self, **kwargs: Any):
        """Return a retriever interface"""
        return self._store.as_retriever(**kwargs)

    def similarity_search(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[Document]:
        """Search for similar documents in Chroma"""
        return self._store.similarity_search(query, k=k, **kwargs)

    def similarity_search_with_score(
        self, query: str, k: int = 4, **kwargs: Any
    ) -> List[tuple[Document, float]]:
        """Search for similar documents in Chroma with score"""
        return self._store.similarity_search_with_score(query, k=k, **kwargs)

    def delete_collection(self) -> None:
        """Delete the entire collection"""
        self._store._client.delete_collection(self._store._collection.name)
