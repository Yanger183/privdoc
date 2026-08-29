"""LLM clients.

``OllamaClient`` talks to a local Ollama server (default; data stays on your
machine). ``RemoteOpenAICompatClient`` is an opt-in adapter for chat-completions
APIs (OpenAI, or any compatible gateway) for users who want a stronger model and
explicitly accept sending their question over the network.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import httpx

from ..config import OllamaConfig

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Contract for chat completion."""

    @abstractmethod
    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        """Return a single assistant reply for the given system/user messages."""


class OllamaClient(LLMClient):
    """Chat completion against a local Ollama server."""

    def __init__(self, config: OllamaConfig):
        self._config = config

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        url = f"{self._config.base_url}{self._config.chat_endpoint}"
        payload = {
            "model": self._config.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        try:
            with httpx.Client(timeout=self._config.timeout_seconds) as client:
                r = client.post(url, json=payload)
                r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama chat failed at {url}: {exc}") from exc

        data = r.json()
        content = data["message"]["content"]
        return content.strip()


class RemoteOpenAICompatClient(LLMClient):
    """Opt-in client for any OpenAI-compatible chat-completions endpoint."""

    def __init__(self, model: str, base_url: str, api_key: str, timeout: float = 120.0):
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout = timeout

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        url = f"{self._base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        }
        try:
            with httpx.Client(timeout=self._timeout) as client:
                r = client.post(url, json=payload, headers=headers)
                r.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Remote chat failed at {url}: {exc}") from exc

        data = r.json()
        content = data["choices"][0]["message"]["content"]
        return content.strip()


def make_llm_client(config) -> LLMClient:
    """Build the right client for ``config`` (remote wins when configured)."""
    if config.remote_llm_base_url:
        return RemoteOpenAICompatClient(
            model=config.ollama.llm_model,
            base_url=config.remote_llm_base_url,
            api_key=config.remote_llm_api_key,
        )
    return OllamaClient(config.ollama)


class LLMError(RuntimeError):
    """Raised when the LLM call fails unrecoverably."""
