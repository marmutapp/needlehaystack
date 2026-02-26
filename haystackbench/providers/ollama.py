"""Ollama provider for HaystackBench (local models)."""
from __future__ import annotations
import logging
from typing import Optional
import httpx
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

class OllamaProvider(BaseProvider):
    """Provider for locally running models via Ollama.

    Args:
        base_url: Ollama server URL (default: http://localhost:11434).
    """
    def __init__(self, base_url: str = "http://localhost:11434") -> None:
        self._base_url = base_url.rstrip("/")
        self._models_cache: Optional[list[ModelInfo]] = None

    async def complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> ProviderResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                response = await client.post(
                    f"{self._base_url}/api/chat", json=payload
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("message", {}).get("content", "")
                prompt_tokens = data.get("prompt_eval_count", 0)
                completion_tokens = data.get("eval_count", 0)
                return ProviderResponse(
                    content=content,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    model=model,
                    provider="ollama",
                    raw_response=data,
                )
            except Exception as e:
                logger.error("Ollama API error: %s", e)
                raise

    def list_models(self) -> list[ModelInfo]:
        """Auto-discover models from the local Ollama instance."""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            return loop.run_until_complete(self._list_models_async())
        except Exception:
            return []

    async def _list_models_async(self) -> list[ModelInfo]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            try:
                response = await client.get(f"{self._base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
                models = []
                for m in data.get("models", []):
                    name = m.get("name", "unknown")
                    size = m.get("size", 0)
                    # Rough context estimate based on model size
                    ctx = 32768 if size > 10_000_000_000 else 8192
                    models.append(ModelInfo(
                        model_id=name,
                        display_name=name,
                        max_context_tokens=ctx,
                        supports_system_prompt=True,
                        cost_per_1m_prompt=0.0,
                        cost_per_1m_completion=0.0,
                    ))
                return models
            except Exception as e:
                logger.warning("Could not list Ollama models: %s", e)
                return []

    def validate_credentials(self) -> bool:
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            models = loop.run_until_complete(self._list_models_async())
            return len(models) >= 0  # True even if no models (server reachable)
        except Exception:
            return False

    @property
    def provider_name(self) -> str:
        return "ollama"
