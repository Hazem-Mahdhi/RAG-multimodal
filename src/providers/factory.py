"""Create the configured LLM provider."""

from ..config import LLM_API_KEY, LLM_API_TIMEOUT, LLM_API_URL, LLM_MODEL, LLM_PROVIDER
from .base import LLMProvider
from .ollama import OllamaProvider
from .openai_compatible import OpenAICompatibleProvider


def create_provider() -> LLMProvider:
    """Create the provider selected by the environment configuration."""
    provider_kwargs = {
        "api_url": LLM_API_URL,
        "model": LLM_MODEL,
        "api_key": LLM_API_KEY,
        "timeout": LLM_API_TIMEOUT,
    }

    if LLM_PROVIDER == "ollama":
        return OllamaProvider(**provider_kwargs)
    if LLM_PROVIDER == "openai":
        return OpenAICompatibleProvider(**provider_kwargs)
    raise ValueError(
        f"Unsupported LLM_PROVIDER={LLM_PROVIDER!r}. "
        "Use 'ollama' or 'openai'."
    )
