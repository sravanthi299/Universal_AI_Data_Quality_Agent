"""
Google Gemini API client wrapper.

Provides a thin, resilient wrapper around the google-generativeai SDK with
graceful handling of missing keys, API failures, rate limits, and empty
responses. When AI is unavailable, callers receive a clear disabled status.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from config import logger, settings

try:
    import google.generativeai as genai

    _GENAI_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency.
    _GENAI_AVAILABLE = False


@dataclass
class GeminiResponse:
    """Normalized response from a Gemini call."""

    success: bool
    text: str
    error: Optional[str] = None


class GeminiClient:
    """Resilient wrapper around the Gemini generative model."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self._logger = logger
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self._model_name = model or settings.gemini_model
        self._model = None
        self._enabled = False
        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying model if possible."""
        if not _GENAI_AVAILABLE:
            self._logger.warning(
                "google-generativeai not installed; AI features disabled."
            )
            return
        if not self._api_key or not self._api_key.strip():
            self._logger.info("No Gemini API key provided; AI features disabled.")
            return
        try:
            genai.configure(api_key=self._api_key)
            self._model = genai.GenerativeModel(self._model_name)
            self._enabled = True
            self._logger.info("Gemini client initialized with model=%s", self._model_name)
        except Exception as exc:  # noqa: BLE001
            self._logger.error("Failed to initialize Gemini: %s", exc)
            self._enabled = False

    @property
    def enabled(self) -> bool:
        """Whether the client is ready to make calls."""
        return self._enabled

    def generate(self, prompt: str) -> GeminiResponse:
        """Generate content for a prompt with retries and error handling.

        Args:
            prompt: The full prompt text.

        Returns:
            A :class:`GeminiResponse`. On failure ``success`` is False and
            ``error`` carries a human-readable message.
        """
        if not self._enabled or self._model is None:
            return GeminiResponse(
                success=False,
                text="",
                error="AI engine disabled: no valid API key or SDK unavailable.",
            )

        attempts = settings.gemini_max_retries + 1
        last_error: Optional[str] = None

        for attempt in range(1, attempts + 1):
            try:
                response = self._model.generate_content(prompt)
                text = self._extract_text(response)
                if not text:
                    last_error = "Empty response from model."
                    self._logger.warning(last_error)
                else:
                    return GeminiResponse(success=True, text=text)
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                self._logger.warning(
                    "Gemini call failed (attempt %d/%d): %s",
                    attempt,
                    attempts,
                    last_error,
                )
                # Exponential backoff for transient/rate-limit errors.
                if attempt < attempts:
                    time.sleep(min(2 ** attempt, 8))

        return GeminiResponse(success=False, text="", error=last_error)

    @staticmethod
    def _extract_text(response: object) -> str:
        """Safely extract text from a Gemini response object."""
        # The SDK exposes a convenience .text property, but it can raise if the
        # response was blocked; guard accordingly.
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        candidates = getattr(response, "candidates", None)
        if candidates:
            collected = []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) if content else None
                if parts:
                    for part in parts:
                        part_text = getattr(part, "text", "")
                        if part_text:
                            collected.append(part_text)
            return "\n".join(collected).strip()
        return ""
