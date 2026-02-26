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
    models: list[dict] = []
    error: str = ""


@router.get("")
async def list_providers(request: Request) -> list[ProviderStatus]:
    """List all providers with connection status."""
    from haystackbench.providers import PROVIDER_REGISTRY

    store = request.app.state.credential_store
    statuses = []
    for name in PROVIDER_REGISTRY:
        has_key = store.has_credentials(name)
        status = ProviderStatus(provider=name, connected=has_key)
        if has_key:
            try:
                from haystackbench.providers import get_provider
                p = get_provider(name, api_key=store.load(name))
                status.models = [
                    {
                        "model_id": m.model_id,
                        "display_name": m.display_name,
                        "max_context_tokens": m.max_context_tokens,
                        "cost_per_1m_prompt": m.cost_per_1m_prompt,
                        "cost_per_1m_completion": m.cost_per_1m_completion,
                    }
                    for m in p.list_models()
                ]
            except Exception as e:
                status.error = str(e)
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
