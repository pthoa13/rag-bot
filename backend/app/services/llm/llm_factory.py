from typing import Optional

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from settings.config import settings


class LLMFactory:
    @staticmethod
    def create(
        provider: Optional[str] = None,
        temperature: float = 0,
        streaming: bool = True,
        **kwargs,
    ) -> BaseChatModel:
        """
        Create a LLM instance based on the provider
        """
        # If no provider specified, use the one from settings
        provider = provider or settings.CHAT_PROVIDER
        kwargs = dict(kwargs)
        model = kwargs.pop("model", settings.OPENAI_MODEL)
        api_key = kwargs.pop("api_key", settings.OPENAI_API_KEY)
        base_url = kwargs.pop("base_url", settings.OPENAI_API_BASE)

        if provider.lower() == "openai":
            return ChatOpenAI(
                temperature=temperature,
                streaming=streaming,
                model=model,
                api_key=api_key,  # type: ignore
                base_url=base_url,
                **kwargs,
            )
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
