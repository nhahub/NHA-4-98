"""Groq-hosted LLM client with lazy initialization and graceful degradation."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class LLM:
    """Chat completions via the Groq API.

    - Lazy: the client is created on the first generate() call.
    - Fail-soft: with no API key or on repeated failure, is_available() turns
      False and callers fall back to retrieval-only responses.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._client = None

    @property
    def model_name(self) -> str:
        return self._model

    def is_available(self) -> bool:
        """True when an API key is configured."""
        return bool(self._api_key)

    def _get_client(self):
        if self._client is None:
            from groq import Groq

            self._client = Groq(api_key=self._api_key)
        return self._client

    def generate(self, messages: list[dict[str, str]]) -> str | None:
        """Generate a reply for a chat message list. None if unavailable/failed."""
        if not self.is_available():
            logger.warning("GROQ_API_KEY not set; skipping LLM generation.")
            return None
        try:
            response = self._get_client().chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            return (response.choices[0].message.content or "").strip() or None
        except Exception:
            logger.exception("Groq completion failed; falling back to retrieval-only.")
            return None
