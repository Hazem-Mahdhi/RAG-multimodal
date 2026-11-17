"""Call an OpenAI-compatible vision-language chat completion endpoint."""

from typing import Any

import requests

from ..config import LLM_API_KEY, LLM_API_TIMEOUT, LLM_MODEL, LLM_API_URL
from .base import LLMProvider


class OpenAICompatibleProvider(LLMProvider):
    """Use a remote or local endpoint implementing chat completions."""

    def __init__(
        self,
        api_url: str = LLM_API_URL,
        model: str = LLM_MODEL,
        api_key: str | None = LLM_API_KEY,
        timeout: float = LLM_API_TIMEOUT,
    ):
        self.api_url = api_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, messages: list[dict[str, Any]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "stop": ["<|im_end|>"],
        }
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        response = requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
