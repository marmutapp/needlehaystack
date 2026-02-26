"""Groq provider for HaystackBench."""
from __future__ import annotations
import logging
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

_GROQ_MODELS = [
    # Llama 4 series
    ModelInfo("meta-llama/llama-4-scout-17b-16e-instruct", "Llama 4 Scout 17B", 128000, True, 0.11, 0.34),
    ModelInfo("meta-llama/llama-4-maverick-17b-128e-instruct", "Llama 4 Maverick 17B", 128000, True, 0.20, 0.60),
    # Llama 3.x series
    ModelInfo("llama-3.3-70b-versatile", "Llama 3.3 70B", 128000, True, 0.59, 0.79),
    ModelInfo("llama-3.1-8b-instant", "Llama 3.1 8B", 128000, True, 0.05, 0.08),
    # Other hosted models
    ModelInfo("qwen/qwen3-32b", "Qwen3 32B", 131000, True, 0.29, 0.59),
    ModelInfo("moonshotai/kimi-k2-instruct-0905", "Kimi K2", 256000, True, 1.00, 3.00),
]

class GroqProvider(BaseProvider):
    """Provider for Groq-hosted open source models (very fast inference)."""
    def __init__(self, api_key: Optional[str] = None) -> None:
        self._api_key = api_key
        self._client: object = None

    def _get_client(self) -> object:
        if self._client is None:
            try:
                from groq import AsyncGroq
            except ImportError as e:
                raise ImportError(
                    "groq not installed. Run: pip install haystackbench[groq]"
                ) from e
            import os
            key = self._api_key or os.environ.get("GROQ_API_KEY")
            if not key:
                raise ValueError("Groq API key not found. Set GROQ_API_KEY env var.")
            self._client = AsyncGroq(api_key=key)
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
            response = await client.chat.completions.create(  # type: ignore[attr-defined]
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
                provider="groq",
                raw_response=response,
            )
        except Exception as e:
            logger.error("Groq API error: %s", e)
            raise

    def list_models(self) -> list[ModelInfo]:
        return list(_GROQ_MODELS)

    def validate_credentials(self) -> bool:
        try:
            self._get_client()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "groq"
