"""Routes for haystack management."""
from __future__ import annotations
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()

BUILT_IN_SOURCES = [
    {"id": "paul_graham", "name": "Paul Graham Essays", "description": "Standard NIAH haystack source — PG essays on startups, creativity, and life.", "language": "en"},
    {"id": "wikipedia", "name": "Wikipedia Articles", "description": "Random Wikipedia articles (configurable topic/language).", "language": "multi"},
    {"id": "arxiv", "name": "arXiv Abstracts", "description": "Computer science and ML paper abstracts.", "language": "en"},
    {"id": "synthetic", "name": "Synthetic Text", "description": "Generated synthetic paragraphs on technical topics.", "language": "en"},
]


@router.get("/sources")
async def list_sources() -> list[dict]:
    """List built-in haystack sources."""
    return BUILT_IN_SOURCES


class HaystackPreviewRequest(BaseModel):
    source: str = "paul_graham"
    target_tokens: int = 4096
    language: str = "en"


@router.post("/generate")
async def generate_haystack(body: HaystackPreviewRequest) -> dict:
    """Generate a haystack and return metadata + preview."""
    from haystackbench.core.haystack import HaystackBuilder
    try:
        builder = HaystackBuilder()
        haystack = builder.build(
            target_tokens=body.target_tokens,
            source=body.source,
            language=body.language,
        )
        return {
            "source": haystack.source,
            "token_count": haystack.token_count,
            "char_count": haystack.char_count,
            "word_count": haystack.word_count,
            "preview": haystack.text[:500],
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
