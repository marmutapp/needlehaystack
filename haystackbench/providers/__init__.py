"""LLM provider registry for HaystackBench."""
from __future__ import annotations
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse
from haystackbench.providers.anthropic import AnthropicProvider
from haystackbench.providers.openai import OpenAIProvider
from haystackbench.providers.google import GoogleProvider
from haystackbench.providers.mistral import MistralProvider
from haystackbench.providers.cohere import CohereProvider
from haystackbench.providers.groq import GroqProvider
from haystackbench.providers.ollama import OllamaProvider

PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "google": GoogleProvider,
    "mistral": MistralProvider,
    "cohere": CohereProvider,
    "groq": GroqProvider,
    "ollama": OllamaProvider,
}

def get_provider(name: str, api_key: Optional[str] = None, **kwargs: object) -> BaseProvider:
    """Instantiate a provider by name.

    Args:
        name: Provider name (anthropic, openai, google, mistral, cohere, groq, ollama).
        api_key: API key (or None to read from environment).
        **kwargs: Additional provider-specific arguments.

    Returns:
        Configured BaseProvider instance.

    Raises:
        ValueError: If provider name is not recognized.
    """
    if name not in PROVIDER_REGISTRY:
        available = ", ".join(sorted(PROVIDER_REGISTRY.keys()))
        raise ValueError(f"Unknown provider '{name}'. Available: {available}")
    cls = PROVIDER_REGISTRY[name]
    if api_key is not None:
        return cls(api_key=api_key, **kwargs)  # type: ignore[call-arg]
    return cls(**kwargs)  # type: ignore[call-arg]

def build_providers_from_config(
    model_configs: list,
    credential_store: Optional[object] = None,
) -> dict[str, BaseProvider]:
    """Build provider instances from a list of ModelConfig objects.

    Args:
        model_configs: List of ModelConfig instances.
        credential_store: Optional CredentialStore for loading API keys.

    Returns:
        Dict mapping provider_name -> BaseProvider instance.
    """
    providers: dict[str, BaseProvider] = {}
    for mc in model_configs:
        if mc.provider in providers:
            continue
        api_key = None
        if credential_store is not None:
            api_key = credential_store.load(mc.provider)  # type: ignore[attr-defined]
        try:
            providers[mc.provider] = get_provider(mc.provider, api_key=api_key)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning("Could not init provider %s: %s", mc.provider, e)
    return providers

__all__ = [
    "BaseProvider", "ModelInfo", "ProviderResponse",
    "AnthropicProvider", "OpenAIProvider", "GoogleProvider",
    "MistralProvider", "CohereProvider", "GroqProvider", "OllamaProvider",
    "PROVIDER_REGISTRY", "get_provider", "build_providers_from_config",
]
