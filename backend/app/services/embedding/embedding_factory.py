from settings.config import settings
from langchain_openai import OpenAIEmbeddings


class EmbeddingsFactory:
    @staticmethod
    def create():
        """
        Factory method to create an embeddings instance based on .env config.
        """
        embeddings_provider = settings.EMBEDDINGS_PROVIDER.lower()

        if embeddings_provider == "openai":
            return OpenAIEmbeddings(
                api_key=settings.OPENAI_API_KEY,  # type: ignore
                model=settings.OPENAI_EMBEDDINGS_MODEL,
            )
        else:
            raise ValueError(f"Unsupported embeddings provider: {embeddings_provider}")
