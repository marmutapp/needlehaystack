"""OpenAI provider for HaystackBench."""

from __future__ import annotations

import logging
from typing import Optional

from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_OPENAI_MODELS = [
    # GPT-4.1 family (1M context)
    ModelInfo("gpt-4.1", "GPT-4.1", 1047576, True, 2.00, 8.00),
    ModelInfo("gpt-4.1-mini", "GPT-4.1 Mini", 1047576, True, 0.40, 1.60),
    ModelInfo("gpt-4.1-nano", "GPT-4.1 Nano", 1047576, True, 0.10, 0.40),
    # GPT-4o family (128K context)
    ModelInfo("gpt-4o", "GPT-4o", 128000, True, 2.50, 10.00),
    ModelInfo("gpt-4o-mini", "GPT-4o Mini", 128000, True, 0.15, 0.60),
    # o-series reasoning models (200K context)
    ModelInfo("o3", "o3", 200000, True, 2.00, 8.00),
    ModelInfo("o3-mini", "o3-mini", 200000, True, 1.10, 4.40),
    ModelInfo("o4-mini", "o4-mini", 200000, True, 1.10, 4.40),
]


class OpenAIProvider(BaseProvider):
    """Provider for OpenAI GPT models.

    Args:
        api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        base_url: Optional custom base URL (for Azure OpenAI or proxies).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as e:
                raise ImportError(
                    "openai package not installed. Run: pip install haystackbench[openai]"
                ) from e
            import os
            key = self._api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError(
                    "OpenAI API key not found. Set OPENAI_API_KEY env var "
                    "or run: haystackbench setup"
                )
            kwargs: dict = {"api_key": key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            self._client = AsyncOpenAI(**kwargs)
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

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        # o3-mini and similar reasoning models don't support temperature
        if not model.startswith("o"):
            kwargs["temperature"] = temperature

        try:
            response = await client.chat.completions.create(**kwargs)  # type: ignore[attr-defined]
            content = response.choices[0].message.content or ""
            usage = response.usage
            return ProviderResponse(
                content=content,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                model=response.model,
                provider="openai",
                raw_response=response,
            )
        except Exception as e:
            logger.error("OpenAI API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_OPENAI_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def supports_streaming(self) -> bool:
        return True
