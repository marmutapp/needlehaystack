"""Secure credential storage with OS keyring and file-based fallback.

Storage priority (highest to lowest):
1. OS keyring (macOS Keychain, Windows Credential Manager, Linux Secret Service)
2. Local credentials file (~/.haystackbench/credentials, mode 0o600)
3. Environment variables (read-only, never written here)

Falls back from keyring → file when no keyring backend is available (common
on WSL and headless Linux servers).
"""
from __future__ import annotations
import json
import logging
import os
from pathlib import Path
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


def _get_data_dir() -> Path:
    data_dir = Path(os.environ.get("HAYSTACKBENCH_DATA_DIR", "~/.haystackbench")).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


class CredentialStore:
    """Credential storage with OS keyring and local file fallback.

    On systems where the OS keyring is available (macOS, Windows, Linux with
    a running secret service) keys are stored there.  On WSL or headless
    Linux servers where no keyring backend is present, keys are stored in
    ``~/.haystackbench/credentials`` with mode 0o600 (owner read/write only).

    In all cases environment variables (ANTHROPIC_API_KEY etc.) are checked as
    a final read-only fallback.
    """

    def __init__(self) -> None:
        self._keyring_available = self._probe_keyring()

    # ── Backend probing ───────────────────────────────────────────────────────

    def _probe_keyring(self) -> bool:
        """Return True only when a *functional* keyring backend is available."""
        try:
            import keyring
        except ImportError:
            logger.info(
                "keyring package not installed — using file-based credential storage "
                "(%s). Install keyring for OS-level key storage.",
                _get_data_dir() / "credentials",
            )
            return False

        # The package is installed, but we need to verify a backend is reachable.
        # `keyring.get_keyring()` returns a Keyring object whose class name tells
        # us whether it's a real backend or the "fail" / "null" stub.
        try:
            backend = keyring.get_keyring()
            backend_type = type(backend).__name__.lower()
            if "fail" in backend_type or "null" in backend_type or "void" in backend_type:
                raise RuntimeError(f"Stub backend: {type(backend).__name__}")
            # Do a live read as a final sanity-check (raises if truly broken)
            keyring.get_password("_haystackbench_probe", "_probe")
            logger.debug("OS keyring backend available: %s", type(backend).__name__)
            return True
        except Exception as exc:
            logger.info(
                "OS keyring backend not usable (%s) — using file-based credential "
                "storage (%s). Tip: install keyrings.alt for a file-backed keyring.",
                exc,
                _get_data_dir() / "credentials",
            )
            return False

    # ── File-based fallback ───────────────────────────────────────────────────

    def _cred_file(self) -> Path:
        return _get_data_dir() / "credentials"

    def _read_file(self) -> dict:
        path = self._cred_file()
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}

    def _write_file(self, data: dict) -> None:
        path = self._cred_file()
        path.write_text(json.dumps(data))
        path.chmod(0o600)

    # ── Public API ────────────────────────────────────────────────────────────

    def save(self, provider: str, api_key: str) -> None:
        """Save an API key for a provider.

        Uses the OS keyring when available, otherwise writes to the local
        credentials file (~/.haystackbench/credentials, mode 0o600).

        Args:
            provider: Provider name (e.g. 'anthropic', 'openai').
            api_key: The API key to store.
        """
        if self._keyring_available:
            try:
                import keyring
                keyring.set_password(_KEYRING_SERVICE, provider, api_key)
                logger.info("Saved credentials for '%s' to OS keyring", provider)
                return
            except Exception as exc:
                logger.warning(
                    "keyring.set_password failed (%s) — falling back to file storage", exc
                )

        # File-based fallback
        creds = self._read_file()
        creds[provider] = api_key
        self._write_file(creds)
        logger.info("Saved credentials for '%s' to %s", provider, self._cred_file())

    def load(self, provider: str) -> Optional[str]:
        """Load an API key for a provider.

        Checks keyring → credentials file → environment variable in order.

        Args:
            provider: Provider name.

        Returns:
            API key string, or None if not found.
        """
        # 1. OS keyring
        if self._keyring_available:
            try:
                import keyring
                key = keyring.get_password(_KEYRING_SERVICE, provider)
                if key:
                    return key
            except Exception as e:
                logger.debug("Keyring lookup failed for '%s': %s", provider, e)

        # 2. Local credentials file
        creds = self._read_file()
        if provider in creds:
            return creds[provider]

        # 3. Environment variable
        env_var = _ENV_VAR_MAP.get(provider, f"{provider.upper()}_API_KEY")
        return os.environ.get(env_var)

    def delete(self, provider: str) -> None:
        """Remove stored credentials for a provider.

        Args:
            provider: Provider name.
        """
        removed_somewhere = False

        if self._keyring_available:
            try:
                import keyring
                keyring.delete_password(_KEYRING_SERVICE, provider)
                logger.info("Deleted credentials for '%s' from OS keyring", provider)
                removed_somewhere = True
            except Exception as e:
                logger.debug("Keyring delete failed for '%s': %s", provider, e)

        # Always clean up the file too (in case it was migrated)
        creds = self._read_file()
        if provider in creds:
            del creds[provider]
            self._write_file(creds)
            removed_somewhere = True

        if not removed_somewhere:
            logger.debug("No stored credentials found to delete for '%s'", provider)

    def list_providers(self) -> list[str]:
        """List providers that have credentials configured (any source)."""
        configured = []
        for provider in list(_ENV_VAR_MAP.keys()):
            if self.load(provider) is not None:
                configured.append(provider)
        return configured

    def has_credentials(self, provider: str) -> bool:
        """Check if credentials are available for a provider."""
        return self.load(provider) is not None

    def load_with_source(self, provider: str) -> tuple[Optional[str], Optional[str]]:
        """Load an API key and return ``(key, source)`` where source is
        ``'keyring'``, ``'file'``, ``'env'``, or ``None``."""
        # 1. OS keyring
        if self._keyring_available:
            try:
                import keyring
                key = keyring.get_password(_KEYRING_SERVICE, provider)
                if key:
                    return key, "keyring"
            except Exception as e:
                logger.debug("Keyring lookup failed for '%s': %s", provider, e)

        # 2. Local credentials file
        creds = self._read_file()
        if provider in creds:
            return creds[provider], "file"

        # 3. Environment variable
        env_var = _ENV_VAR_MAP.get(provider, f"{provider.upper()}_API_KEY")
        env_key = os.environ.get(env_var)
        if env_key:
            return env_key, "env"

        return None, None
