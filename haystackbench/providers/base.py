"""Abstract base class for LLM provider integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelInfo:
    """Information about a model available from a provider."""
    model_id: str
    display_name: str
    max_context_tokens: int
    supports_system_prompt: bool = True
    cost_per_1m_prompt: float = 0.0
    cost_per_1m_completion: float = 0.0


@dataclass
class ProviderResponse:
    """Standardized response from any LLM provider."""
    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str
    provider: str
    raw_response: object = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class BaseProvider(ABC):
    """Abstract base for all LLM provider integrations.

    Implementors must provide async complete(), list_models(), and validate_credentials().
    """

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        model: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        system_prompt: Optional[str] = None,
    ) -> ProviderResponse:
        """Send a completion request to the provider.

        Args:
            prompt: The user message / document + question text.
            model: Model identifier string.
            max_tokens: Maximum tokens in the response.
            temperature: Sampling temperature (0.0 = deterministic).
            system_prompt: Optional system/instruction message.

        Returns:
            ProviderResponse with content and token counts.
        """

    @abstractmethod
    def list_models(self) -> list[ModelInfo]:
        """Return metadata for all models available from this provider."""

    @abstractmethod
    def validate_credentials(self) -> bool:
        """Return True if credentials are valid and the provider is reachable."""

    @property
    def provider_name(self) -> str:
        """Short lowercase name for this provider."""
        return self.__class__.__name__.lower().replace("provider", "")

    @property
    def supports_streaming(self) -> bool:
        return False
