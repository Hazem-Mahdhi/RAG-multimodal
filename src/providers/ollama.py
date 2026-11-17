"""Call Ollama through its OpenAI-compatible chat completion endpoint."""

from .openai_compatible import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    """Use a model managed locally by Ollama."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
