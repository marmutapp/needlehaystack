"""LLM provider registry for HaystackBench."""
from __future__ import annotations
import logging
from typing import Optional
from haystackbench.providers.base import BaseProvider, ModelInfo, ProviderResponse

logger = logging.getLogger(__name__)

# Each provider is imported individually so that a missing optional dependency
# (e.g. httpx for Ollama, google-generativeai for Google) only disables that
# provider rather than breaking the entire package import.

from haystackbench.providers.anthropic import AnthropicProvider
from haystackbench.providers.openai import OpenAIProvider

try:
    from haystackbench.providers.google import GoogleProvider
except ImportError:
    GoogleProvider = None  # type: ignore[assignment,misc]
    logger.debug("Google provider unavailable (pip install haystackbench[google])")

try:
    from haystackbench.providers.mistral import MistralProvider
except ImportError:
    MistralProvider = None  # type: ignore[assignment,misc]
    logger.debug("Mistral provider unavailable (pip install haystackbench[mistral])")

try:
    from haystackbench.providers.cohere import CohereProvider
except ImportError:
    CohereProvider = None  # type: ignore[assignment,misc]
    logger.debug("Cohere provider unavailable (pip install haystackbench[cohere])")

try:
    from haystackbench.providers.groq import GroqProvider
except ImportError:
    GroqProvider = None  # type: ignore[assignment,misc]
    logger.debug("Groq provider unavailable (pip install haystackbench[groq])")

try:
    from haystackbench.providers.ollama import OllamaProvider
except ImportError:
    OllamaProvider = None  # type: ignore[assignment,misc]
    logger.debug("Ollama provider unavailable (pip install haystackbench[ollama])")

# Build registry from whichever providers are available
PROVIDER_REGISTRY: dict[str, type[BaseProvider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
}
for _name, _cls in [
    ("google",    GoogleProvider),
    ("mistral",   MistralProvider),
    ("cohere",    CohereProvider),
    ("groq",      GroqProvider),
    ("ollama",    OllamaProvider),
]:
    if _cls is not None:
        PROVIDER_REGISTRY[_name] = _cls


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
            logger.warning("Could not init provider %s: %s", mc.provider, e)
    return providers

__all__ = [
    "BaseProvider", "ModelInfo", "ProviderResponse",
    "AnthropicProvider", "OpenAIProvider",
    "GoogleProvider", "MistralProvider", "CohereProvider", "GroqProvider", "OllamaProvider",
    "PROVIDER_REGISTRY", "get_provider", "build_providers_from_config",
]
