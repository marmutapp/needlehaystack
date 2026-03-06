"""Google Gemini provider for HaystackBench.

Uses the google-genai SDK (successor to the deprecated google-generativeai).
"""
from __future__ import annotations
import logging
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_GOOGLE_MODELS = [
    # Gemini 3.x — Preview (not yet GA, 1M context)
    ModelInfo("gemini-3.1-pro-preview", "Gemini 3.1 Pro Preview", 1000000, True, 2.00, 12.00),
    ModelInfo("gemini-3-pro-preview", "Gemini 3 Pro Preview", 1000000, True, 2.00, 12.00),
    ModelInfo("gemini-3-flash-preview", "Gemini 3 Flash Preview", 1000000, True, 0.50, 3.00),
    # Gemini 2.5 — GA (1M context)
    ModelInfo("gemini-2.5-pro", "Gemini 2.5 Pro", 1000000, True, 1.25, 10.00),
    ModelInfo("gemini-2.5-flash", "Gemini 2.5 Flash", 1000000, True, 0.30, 2.50),
    ModelInfo("gemini-2.5-flash-lite", "Gemini 2.5 Flash Lite", 1000000, True, 0.10, 0.40),
    # Gemini 2.0 — retiring June 1 2026 (1M context)
    ModelInfo("gemini-2.0-flash", "Gemini 2.0 Flash", 1000000, True, 0.10, 0.40),
    ModelInfo("gemini-2.0-flash-lite", "Gemini 2.0 Flash Lite", 1000000, True, 0.10, 0.40),
]

class GoogleProvider(BaseProvider):
    """Provider for Google Gemini models.
    Args:
        api_key: Google API key. If None, reads from GOOGLE_API_KEY env var.
    """
    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                from google import genai
            except ImportError as e:
                raise ImportError(
                    "google-genai not installed. Run: pip install google-genai"
                ) from e
            import os
            key = self._api_key or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise ValueError("Google API key not found. Set GOOGLE_API_KEY env var.")
            self._client = genai.Client(api_key=key)
        return self._client

    async def complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> ProviderResponse:
        import asyncio
        from google.genai import types

        client = self._get_client()

        # Disable all safety filters — HaystackBench tests recall on benign text
        # (e.g. Paul Graham essays with injected numeric values). Safety blocks
        # produce false negatives that corrupt benchmark results.
        safety_settings = [
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.OFF,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.OFF,
            ),
        ]

        config = types.GenerateContentConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
            safety_settings=safety_settings,
            system_instruction=system_prompt,
        )

        # finish_reason codes: STOP (normal), SAFETY, RECITATION,
        # OTHER, BLOCKLIST, PROHIBITED_CONTENT, SPII
        _BLOCKED_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}

        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, lambda: client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=config,
                )
            )
            # Check candidate finish_reason before accessing .text — the accessor
            # raises an opaque exception when there are no content parts (e.g. safety block).
            candidate = response.candidates[0] if response.candidates else None
            if candidate is not None and candidate.finish_reason:
                reason_str = str(candidate.finish_reason).upper()
                # finish_reason may be an enum or a string; normalise
                reason_name = reason_str.rsplit(".", 1)[-1]  # strip enum prefix if present
                if reason_name in _BLOCKED_REASONS:
                    raise ValueError(
                        f"gemini_blocked: response blocked by Gemini (finish_reason={reason_name}). "
                        "Content was filtered and cannot be evaluated."
                    )
            content = response.text or ""
            # Extract token counts from usage_metadata when available
            usage = getattr(response, "usage_metadata", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
                completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
            else:
                prompt_tokens = len(prompt.split())
                completion_tokens = len(content.split())
            return ProviderResponse(
                content=content,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                model=model,
                provider="google",
                raw_response=response,
            )
        except Exception as e:
            logger.error("Google API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_GOOGLE_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "google"
