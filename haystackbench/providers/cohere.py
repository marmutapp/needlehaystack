"""Cohere provider for HaystackBench."""
from __future__ import annotations
import logging
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_COHERE_MODELS = [
    # Current generation (as of Feb 2026)
    ModelInfo("command-a-03-2025", "Command A", 256000, True, 2.50, 10.00),
    ModelInfo("command-a-reasoning-03-2025", "Command A Reasoning", 256000, True, 2.50, 10.00),
    ModelInfo("command-r-plus-08-2024", "Command R+", 128000, True, 2.50, 10.00),
    ModelInfo("command-r-08-2024", "Command R", 128000, True, 0.15, 0.60),
    ModelInfo("command-r7b-12-2024", "Command R7B", 128000, True, 0.0375, 0.15),
]

class CohereProvider(BaseProvider):
    """Provider for Cohere Command models."""
    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                import cohere
            except ImportError as e:
                raise ImportError(
                    "cohere not installed. Run: pip install haystackbench[cohere]"
                ) from e
            import os
            key = self._api_key or os.environ.get("COHERE_API_KEY")
            if not key:
                raise ValueError("Cohere API key not found. Set COHERE_API_KEY env var.")
            self._client = cohere.AsyncClientV2(api_key=key)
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
            response = await client.chat(  # type: ignore[attr-defined]
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.message.content[0].text if response.message.content else ""
            usage = response.usage
            return ProviderResponse(
                content=content,
                prompt_tokens=usage.tokens.input_tokens if usage and usage.tokens else 0,
                completion_tokens=usage.tokens.output_tokens if usage and usage.tokens else 0,
                model=model,
                provider="cohere",
                raw_response=response,
            )
        except Exception as e:
            logger.error("Cohere API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_COHERE_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "cohere"
