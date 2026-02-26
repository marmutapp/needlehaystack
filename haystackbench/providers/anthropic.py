"""Anthropic Claude provider for HaystackBench."""

from __future__ import annotations

import logging
from typing import Optional

from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_ANTHROPIC_MODELS = [
    # Active models — Claude 4.x (as of Feb 2026)
    ModelInfo("claude-opus-4-6", "Claude Opus 4.6", 200000, True, 5.00, 25.00),
    ModelInfo("claude-opus-4-5-20251101", "Claude Opus 4.5", 200000, True, 5.00, 25.00),
    ModelInfo("claude-sonnet-4-6", "Claude Sonnet 4.6", 200000, True, 3.00, 15.00),
    ModelInfo("claude-sonnet-4-5-20250929", "Claude Sonnet 4.5", 200000, True, 3.00, 15.00),
    ModelInfo("claude-haiku-4-5-20251001", "Claude Haiku 4.5", 200000, True, 1.00, 5.00),
    # Legacy (still callable via API)
    ModelInfo("claude-sonnet-4-20250514", "Claude Sonnet 4 (legacy)", 200000, True, 3.00, 15.00),
    ModelInfo("claude-opus-4-20250514", "Claude Opus 4 (legacy)", 200000, True, 15.00, 75.00),
    ModelInfo("claude-3-7-sonnet-20250219", "Claude 3.7 Sonnet (legacy)", 200000, True, 3.00, 15.00),
    ModelInfo("claude-3-5-haiku-20241022", "Claude 3.5 Haiku (legacy)", 200000, True, 0.80, 4.00),
    ModelInfo("claude-3-haiku-20240307", "Claude 3 Haiku (legacy)", 200000, True, 0.25, 1.25),
]


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic Claude models.

    Args:
        api_key: Anthropic API key. If None, reads from ANTHROPIC_API_KEY env var.
    """

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:
                raise ImportError(
                    "anthropic package not installed. Run: pip install haystackbench[anthropic]"
                ) from e
            import os
            key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise ValueError(
                    "Anthropic API key not found. Set ANTHROPIC_API_KEY env var "
                    "or run: haystackbench setup"
                )
            self._client = anthropic.AsyncAnthropic(api_key=key)
        return self._client

    async def complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> ProviderResponse:
        client = self._get_client()

        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        try:
            response = await client.messages.create(**kwargs)  # type: ignore[attr-defined]
            content = response.content[0].text if response.content else ""
            return ProviderResponse(
                content=content,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
                model=response.model,
                provider="anthropic",
                raw_response=response,
            )
        except Exception as e:
            logger.error("Anthropic API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_ANTHROPIC_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def supports_streaming(self) -> bool:
        return True
