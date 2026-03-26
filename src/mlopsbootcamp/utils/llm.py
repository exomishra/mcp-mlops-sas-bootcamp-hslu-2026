"""Unified LLM client — supports Groq (default) and Ollama (local fallback).

Both providers expose an OpenAI-compatible API, so a single client works
for either.  The provider is selected via ``config.llm.provider`` or the
explicit ``provider`` kwarg.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from openai import OpenAI, RateLimitError

from mlopsbootcamp.config import PipelineConfig


class LLMClient:
    """Unified LLM client for Groq and Ollama.

    Parameters
    ----------
    provider:
        ``"groq"`` (default, free API) or ``"ollama"`` (local).
    model:
        Model name.  Defaults depend on provider:
        - groq: ``"llama-3.3-70b-versatile"``
        - ollama: ``"qwen3.5:4b"``
    base_url:
        API base URL.  Defaults depend on provider:
        - groq: ``"https://api.groq.com/openai/v1"``
        - ollama: ``"http://localhost:11434/v1"``
    temperature:
        Sampling temperature.
    api_key:
        API key.  For Groq, reads from ``GROQ_API_KEY`` env var if not
        provided.  For Ollama, no key is needed.
    config:
        Optional ``PipelineConfig``; overrides all other kwargs.
    """

    def __init__(
        self,
        provider: str = "groq",
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.3,
        api_key: str | None = None,
        config: PipelineConfig | None = None,
    ) -> None:
        if config is not None:
            provider = getattr(config.llm, "provider", "groq")
            model = config.llm.model
            base_url = config.llm.base_url
            temperature = config.llm.temperature

        self.provider = provider
        self.temperature = temperature

        # Set defaults based on provider
        if provider == "openai":
            self.model = model or "gpt-4o-mini"
            api_base = base_url or "https://api.openai.com/v1"
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            if not resolved_key:
                raise ValueError(
                    "OPENAI_API_KEY not set. See setup_instructions.md for setup instructions."
                )
        elif provider == "groq":
            self.model = model or "llama-3.3-70b-versatile"
            api_base = base_url or "https://api.groq.com/openai/v1"
            resolved_key = api_key or os.environ.get("GROQ_API_KEY", "")
            if not resolved_key:
                raise ValueError(
                    "GROQ_API_KEY not set. See setup_instructions.md for setup instructions."
                )
        elif provider == "ollama":
            self.model = model or "qwen3.5:4b"
            raw_url = base_url or "http://localhost:11434"
            api_base = raw_url if raw_url.endswith("/v1") else f"{raw_url.rstrip('/')}/v1"
            resolved_key = "ollama"
        else:
            raise ValueError(f"Unknown provider: {provider!r}. Use 'openai', 'groq', or 'ollama'.")

        self._client = OpenAI(base_url=api_base, api_key=resolved_key)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def _call_with_retry(self, **kwargs) -> Any:
        """Call the API with automatic retry on rate limit errors."""
        for attempt in range(3):
            try:
                return self._client.chat.completions.create(**kwargs)
            except RateLimitError as e:
                wait = 30 * (attempt + 1)
                print(f"  Rate limit hit — waiting {wait}s before retry ({attempt + 1}/3)...")
                time.sleep(wait)
        # Final attempt without catch
        return self._client.chat.completions.create(**kwargs)

    def chat(self, messages: list[dict[str, Any]]) -> str:
        """Send a chat completion request and return the response text.

        Parameters
        ----------
        messages:
            A list of message dicts, each with ``role`` and ``content`` keys.

        Returns
        -------
        str
            The assistant's reply as plain text.
        """
        response = self._call_with_retry(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
        )
        return response.choices[0].message.content

    def chat_json(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Send a chat completion and parse the response as JSON.

        If parsing fails the raw text is returned under the key ``"raw"``.
        """
        response = self._call_with_retry(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}


# Backward-compatible alias
OllamaClient = LLMClient
