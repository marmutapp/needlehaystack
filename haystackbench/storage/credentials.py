"""Secure credential storage using OS keyring.

Falls back to environment variables when keyring is unavailable
(useful for CI/CD environments).
"""
from __future__ import annotations
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

_KEYRING_SERVICE = "haystackbench"
_ENV_VAR_MAP = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "cohere": "COHERE_API_KEY",
    "groq": "GROQ_API_KEY",
}


class CredentialStore:
    """Secure credential storage backed by OS keyring.

    Storage priority (highest to lowest):
    1. OS keyring (macOS Keychain, Windows Credential Manager, Linux Secret Service)
    2. Environment variables (ANTHROPIC_API_KEY, OPENAI_API_KEY, etc.)

    API keys are NEVER stored in plain files or SQLite.
    """

    def __init__(self) -> None:
        self._keyring_available = self._check_keyring()

    def _check_keyring(self) -> bool:
        try:
            import keyring  # noqa: F401
            return True
        except ImportError:
            logger.warning(
                "keyring package not available. Credentials will only be read from "
                "environment variables. Install keyring for secure storage: pip install keyring"
            )
            return False

    def save(self, provider: str, api_key: str) -> None:
        """Save an API key for a provider.

        Args:
            provider: Provider name (e.g. 'anthropic', 'openai').
            api_key: The API key to store.

        Raises:
            RuntimeError: If keyring is unavailable and no other storage is possible.
        """
        if not self._keyring_available:
            raise RuntimeError(
                "Cannot save credentials: keyring package not installed. "
                "Install it with: pip install keyring\n"
                f"Alternatively, set the {_ENV_VAR_MAP.get(provider, provider.upper() + '_API_KEY')} "
                "environment variable."
            )
        import keyring
        keyring.set_password(_KEYRING_SERVICE, provider, api_key)
        logger.info("Saved credentials for provider '%s' to OS keyring", provider)

    def load(self, provider: str) -> Optional[str]:
        """Load an API key for a provider.

        Tries keyring first, then environment variable.

        Args:
            provider: Provider name.

        Returns:
            API key string, or None if not found.
        """
        # Try keyring first
        if self._keyring_available:
            try:
                import keyring
                key = keyring.get_password(_KEYRING_SERVICE, provider)
                if key:
                    return key
            except Exception as e:
                logger.debug("Keyring lookup failed for '%s': %s", provider, e)

        # Fall back to environment variable
        env_var = _ENV_VAR_MAP.get(provider, f"{provider.upper()}_API_KEY")
        env_key = os.environ.get(env_var)
        if env_key:
            return env_key

        return None

    def delete(self, provider: str) -> None:
        """Remove stored credentials for a provider.

        Args:
            provider: Provider name.
        """
        if not self._keyring_available:
            logger.warning("Cannot delete from keyring: package not installed.")
            return
        try:
            import keyring
            keyring.delete_password(_KEYRING_SERVICE, provider)
            logger.info("Deleted credentials for provider '%s'", provider)
        except Exception as e:
            logger.warning("Could not delete credentials for '%s': %s", provider, e)

    def list_providers(self) -> list[str]:
        """List providers that have credentials configured (keyring or env var)."""
        configured = []
        all_providers = list(_ENV_VAR_MAP.keys())
        for provider in all_providers:
            if self.load(provider) is not None:
                configured.append(provider)
        return configured

    def has_credentials(self, provider: str) -> bool:
        """Check if credentials are available for a provider."""
        return self.load(provider) is not None
