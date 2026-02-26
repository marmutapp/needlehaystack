"""Mistral AI provider for HaystackBench."""
from __future__ import annotations
import logging
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_MISTRAL_MODELS = [
    # Premier models (as of Feb 2026)
    ModelInfo("mistral-large-latest", "Mistral Large 3 (2512)", 256000, True, 0.50, 1.50),
    ModelInfo("mistral-medium-latest", "Mistral Medium 3.1", 128000, True, 0.40, 2.00),
    ModelInfo("devstral-medium", "Devstral Medium", 128000, True, 0.40, 2.00),
    ModelInfo("codestral-latest", "Codestral 2508", 256000, True, 0.30, 0.90),
    # Efficient models
    ModelInfo("mistral-small-latest", "Mistral Small 3.2", 128000, True, 0.06, 0.18),
    ModelInfo("devstral-small", "Devstral Small 1.1", 128000, True, 0.10, 0.30),
    ModelInfo("ministral-3b-latest", "Ministral 3B", 131000, True, 0.04, 0.04),
    # Reasoning models
    ModelInfo("magistral-medium-latest", "Magistral Medium", 40000, True, 2.00, 5.00),
    ModelInfo("magistral-small-latest", "Magistral Small", 40000, True, 0.50, 1.50),
]

class MistralProvider(BaseProvider):
    """Provider for Mistral AI models."""
    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                from mistralai import Mistral
            except ImportError as e:
                raise ImportError(
                    "mistralai not installed. Run: pip install haystackbench[mistral]"
                ) from e
            import os
            key = self._api_key or os.environ.get("MISTRAL_API_KEY")
            if not key:
                raise ValueError("Mistral API key not found. Set MISTRAL_API_KEY env var.")
            self._client = Mistral(api_key=key)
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
        try:
            response = await client.chat.complete_async(  # type: ignore[attr-defined]
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content or ""
            usage = response.usage
            return ProviderResponse(
                content=content,
                prompt_tokens=usage.prompt_tokens if usage else 0,
                completion_tokens=usage.completion_tokens if usage else 0,
                model=model,
                provider="mistral",
                raw_response=response,
            )
        except Exception as e:
            logger.error("Mistral API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_MISTRAL_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "mistral"
