"""Routes for provider and credential management."""
from __future__ import annotations
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel

router = APIRouter()


class CredentialRequest(BaseModel):
    api_key: str


class ProviderStatus(BaseModel):
    provider: str
    connected: bool
    credential_source: str = ""  # "keyring", "env", or ""
    models: list[dict] = []
    error: str = ""


@router.get("")
async def list_providers(request: Request) -> list[ProviderStatus]:
    """List all providers with connection status.

    Each provider's model list is the union of built-in static models and any
    user-defined custom models.  Custom models override built-in entries with
    the same model_id (useful for updating pricing without a code change).
    """
    from haystackbench.providers import PROVIDER_REGISTRY

    credential_store = request.app.state.credential_store
    custom_model_store = request.app.state.custom_model_store

    # Load all custom models once, keyed by provider
    custom_by_provider: dict[str, dict] = {}
    for row in await custom_model_store.list_models():
        custom_by_provider.setdefault(row["provider"], {})[row["model_id"]] = {
            "model_id": row["model_id"],
            "display_name": row["display_name"],
            "max_context_tokens": row["max_context_tokens"],
            "cost_per_1m_prompt": row["cost_per_1m_prompt"],
            "cost_per_1m_completion": row["cost_per_1m_completion"],
            "custom": True,
        }

    statuses = []
    for name in PROVIDER_REGISTRY:
        api_key, source = credential_store.load_with_source(name)
        status = ProviderStatus(
            provider=name,
            connected=api_key is not None,
            credential_source=source or "",
        )

        # Start with built-in models (if provider is connected)
        built_in: dict[str, dict] = {}
        if api_key:
            try:
                from haystackbench.providers import get_provider
                p = get_provider(name, api_key=api_key)
                for m in p.list_models():
                    built_in[m.model_id] = {
                        "model_id": m.model_id,
                        "display_name": m.display_name,
                        "max_context_tokens": m.max_context_tokens,
                        "cost_per_1m_prompt": m.cost_per_1m_prompt,
                        "cost_per_1m_completion": m.cost_per_1m_completion,
                        "custom": False,
                    }
            except Exception as e:
                status.error = str(e)

        # Merge: custom models override built-ins with the same model_id,
        # and custom models for unconfigured providers are still shown.
        merged = {**built_in, **custom_by_provider.get(name, {})}
        status.models = list(merged.values())

        # Mark provider as connected if it has custom models even without a key
        if not status.connected and custom_by_provider.get(name):
            status.connected = True
            status.credential_source = "custom_models_only"

        statuses.append(status)
    return statuses


@router.post("/{provider}/credentials")
async def save_credentials(
    provider: str, request: Request, body: CredentialRequest
) -> dict:
    """Save API key for a provider to OS keyring."""
    store = request.app.state.credential_store
    try:
        store.save(provider, body.api_key)
        return {"status": "saved", "provider": provider}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.delete("/{provider}/credentials")
async def delete_credentials(provider: str, request: Request) -> dict:
    """Remove stored credentials for a provider."""
    store = request.app.state.credential_store
    store.delete(provider)
    return {"status": "deleted", "provider": provider}


@router.post("/{provider}/test")
async def test_credentials(provider: str, request: Request) -> dict:
    """Test credentials and return available models."""
    from haystackbench.providers import get_provider

    store = request.app.state.credential_store
    api_key = store.load(provider)
    if not api_key:
        raise HTTPException(status_code=401, detail=f"No credentials for provider '{provider}'")
    try:
        p = get_provider(provider, api_key=api_key)
        valid = p.validate_credentials()
        if not valid:
            raise HTTPException(status_code=401, detail="Invalid credentials")
        models = [
            {"model_id": m.model_id, "display_name": m.display_name,
             "max_context_tokens": m.max_context_tokens}
            for m in p.list_models()
        ]
        return {"status": "connected", "provider": provider, "models": models}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
