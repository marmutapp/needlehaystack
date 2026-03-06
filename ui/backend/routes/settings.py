"""Routes for application settings — custom models, etc."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter()


# ── Request / response models ─────────────────────────────────────────────────

class CustomModelRequest(BaseModel):
    provider: str
    model_id: str
    display_name: str
    max_context_tokens: int = Field(ge=256)
    supports_system_prompt: bool = True
    cost_per_1m_prompt: float = Field(default=0.0, ge=0.0)
    cost_per_1m_completion: float = Field(default=0.0, ge=0.0)


# ── Custom model routes (/api/settings/models) ────────────────────────────────

@router.get("/models")
async def list_custom_models(request: Request) -> list[dict]:
    """List all user-defined custom models."""
    store = request.app.state.custom_model_store
    return await store.list_models()


@router.post("/models", status_code=201)
async def add_custom_model(request: Request, body: CustomModelRequest) -> dict:
    """Add or update a custom model."""
    store = request.app.state.custom_model_store
    try:
        return await store.add_model(
            provider=body.provider,
            model_id=body.model_id,
            display_name=body.display_name,
            max_context_tokens=body.max_context_tokens,
            supports_system_prompt=body.supports_system_prompt,
            cost_per_1m_prompt=body.cost_per_1m_prompt,
            cost_per_1m_completion=body.cost_per_1m_completion,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.delete("/models/{provider}/{model_id}")
async def delete_custom_model(
    provider: str, model_id: str, request: Request
) -> dict:
    """Delete a custom model."""
    store = request.app.state.custom_model_store
    deleted = await store.delete_model(provider, model_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Custom model not found")
    return {"status": "deleted", "provider": provider, "model_id": model_id}


# ── Custom needle routes (/api/settings/needles) ──────────────────────────────

class CustomNeedleRequest(BaseModel):
    needle_text: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    name: str = ""
    question: str = ""


@router.get("/needles")
async def list_custom_needles(request: Request) -> list[dict]:
    """List all user-defined custom needles."""
    store = request.app.state.custom_needle_store
    return await store.list_needles()


@router.post("/needles", status_code=201)
async def add_custom_needle(request: Request, body: CustomNeedleRequest) -> dict:
    """Add a new custom needle to the library."""
    store = request.app.state.custom_needle_store
    return await store.add_needle(
        needle_text=body.needle_text,
        expected_answer=body.expected_answer,
        name=body.name,
        question=body.question,
    )


@router.put("/needles/{needle_id}")
async def update_custom_needle(
    needle_id: int, request: Request, body: CustomNeedleRequest
) -> dict:
    """Update an existing custom needle."""
    store = request.app.state.custom_needle_store
    updated = await store.update_needle(
        needle_id=needle_id,
        needle_text=body.needle_text,
        expected_answer=body.expected_answer,
        name=body.name,
        question=body.question,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Custom needle not found")
    return {"status": "updated", "id": needle_id}


@router.delete("/needles/{needle_id}")
async def delete_custom_needle(needle_id: int, request: Request) -> dict:
    """Delete a custom needle from the library."""
    store = request.app.state.custom_needle_store
    deleted = await store.delete_needle(needle_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Custom needle not found")
    return {"status": "deleted", "id": needle_id}
