"""Google Gen AI SDK client wrapper with retries, timeouts, and safe error handling."""

from __future__ import annotations

import json
import os
import time
from typing import Any, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

T = TypeVar("T", bound=BaseModel)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_MS = 90_000


class GeminiAPIError(RuntimeError):
    """Raised when the Gemini API cannot complete a request safely."""


def get_gemini_api_key(override_key: str | None = None) -> str:
    """Retrieve the Gemini API key from an explicit override or environment."""
    load_dotenv(override=False)
    key = (override_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key or key == "your_gemini_api_key_here":
        raise GeminiAPIError(
            "GEMINI_API_KEY is missing or unconfigured. "
            "Set GEMINI_API_KEY in your .env file or environment variables."
        )
    return key


def get_gemini_model(override_model: str | None = None) -> str:
    """Return configured Gemini model name."""
    load_dotenv(override=False)
    return (override_model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


def _is_retryable_error(exc: Exception) -> bool:
    """Identify transient rate-limit, quota, timeout, or 5xx API errors."""
    msg = str(exc).lower()
    retry_tokens = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "503",
        "500",
        "502",
        "504",
        "timeout",
        "timed out",
        "unavailable",
        "connection",
    )
    return any(tok in msg for tok in retry_tokens)


class GeminiClient:
    """Thin wrapper around ``google.genai.Client`` with structured output and retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 2.0,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        resolved_key = get_gemini_api_key(api_key)
        self.model = get_gemini_model(model)
        self.max_retries = max(1, max_retries)
        self.base_delay_sec = base_delay_sec
        self._client = genai.Client(
            api_key=resolved_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float = 0.1,
    ) -> T:
        """Generate a Pydantic-validated structured JSON response from Gemini."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system_instruction,
        )
        raw_text = self._call_with_retries(contents=prompt, config=config)
        try:
            if hasattr(schema, "model_validate_json"):
                return schema.model_validate_json(raw_text)
            return schema.model_validate(json.loads(raw_text))
        except Exception as exc:
            raise GeminiAPIError(
                f"Gemini returned malformed JSON that failed {schema.__name__} validation: {exc}"
            ) from exc

    def generate_structured_multimodal(
        self,
        parts: list[Any],
        schema: type[T],
        system_instruction: str | None = None,
        temperature: float = 0.05,
    ) -> T:
        """Generate a Pydantic-validated JSON response from multimodal text/image parts."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            system_instruction=system_instruction,
        )
        raw_text = self._call_with_retries(contents=parts, config=config)
        try:
            if hasattr(schema, "model_validate_json"):
                return schema.model_validate_json(raw_text)
            return schema.model_validate(json.loads(raw_text))
        except Exception as exc:
            raise GeminiAPIError(
                f"Gemini returned malformed multimodal JSON for {schema.__name__}: {exc}"
            ) from exc

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.25,
    ) -> str:
        """Generate freeform Markdown/text from Gemini."""
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        return self._call_with_retries(contents=prompt, config=config)

    def _call_with_retries(
        self,
        contents: Any,
        config: types.GenerateContentConfig,
    ) -> str:
        """Invoke ``models.generate_content`` with bounded exponential backoff."""
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise GeminiAPIError("Gemini returned an empty response.")
                return text
            except Exception as exc:
                last_error = exc
                if attempt < self.max_retries and _is_retryable_error(exc):
                    time.sleep(self.base_delay_sec * (2 ** (attempt - 1)))
                    continue
                break

        raise GeminiAPIError(
            f"Gemini API request failed after {self.max_retries} attempt(s): {last_error}"
        ) from last_error
