"""Define the common interface used by all LLM providers."""

from abc import ABC, abstractmethod
from typing import Any


class LLMProvider(ABC):
    """Generate responses from text or multimodal chat messages."""

    @abstractmethod
    def generate(self, messages: list[dict[str, Any]]) -> str:
        """Generate one response for the provided chat messages."""
