"""Google Gemini provider for HaystackBench."""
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
        self._genai: object = None

    def _get_genai(self) -> object:
        if self._genai is None:
            try:
                import google.generativeai as genai
            except ImportError as e:
                raise ImportError(
                    "google-generativeai not installed. Run: pip install haystackbench[google]"
                ) from e
            import os
            key = self._api_key or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise ValueError("Google API key not found. Set GOOGLE_API_KEY env var.")
            genai.configure(api_key=key)
            self._genai = genai
        return self._genai

    async def complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> ProviderResponse:
        import asyncio
        genai = self._get_genai()
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        gen_model = genai.GenerativeModel(model)  # type: ignore[attr-defined]
        config = genai.GenerationConfig(  # type: ignore[attr-defined]
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None, lambda: gen_model.generate_content(full_prompt, generation_config=config)
            )
            content = response.text or ""
            # Gemini doesn't always return token counts - estimate
            prompt_tokens = len(full_prompt.split()) * 1  # rough
            completion_tokens = len(content.split()) * 1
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
            self._get_genai()
            return True
        except (ValueError, ImportError):
            return False

    @property
    def provider_name(self) -> str:
        return "google"
