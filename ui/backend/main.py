"""HaystackBench FastAPI web application.

Run with: uvicorn ui.backend.main:app --host 127.0.0.1 --port 8080
Or via:   haystackbench serve
"""
from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

_FRONTEND_BUILD = Path(__file__).parent.parent / "frontend" / "build"

from ui.backend.routes import models as models_router
from ui.backend.routes import tests as tests_router
from ui.backend.routes import results as results_router
from ui.backend.routes import haystacks as haystacks_router
from ui.backend.routes import settings as settings_router
from ui.backend.websocket import router as ws_router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize services on startup, clean up on shutdown."""
    from haystackbench.storage.results import ResultStore
    from haystackbench.storage.credentials import CredentialStore
    from haystackbench.storage.cache import ResponseCache
    from haystackbench.storage.custom_models import CustomModelStore
    from haystackbench.storage.custom_needles import CustomNeedleStore

    result_store = ResultStore()
    await result_store.init_db()

    custom_model_store = CustomModelStore()
    await custom_model_store.init_db()

    custom_needle_store = CustomNeedleStore()
    await custom_needle_store.init_db()

    app.state.result_store = result_store
    app.state.credential_store = CredentialStore()
    app.state.response_cache = ResponseCache()
    app.state.custom_model_store = custom_model_store
    app.state.custom_needle_store = custom_needle_store
    app.state.active_experiments: dict = {}

    logger.info("HaystackBench backend started")
    yield
    logger.info("HaystackBench backend shutting down")


app = FastAPI(
    title="HaystackBench API",
    description="NIAH evaluation framework REST API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(models_router.router, prefix="/api/providers", tags=["providers"])
app.include_router(tests_router.router, prefix="/api/experiments", tags=["experiments"])
app.include_router(results_router.router, prefix="/api/results", tags=["results"])
app.include_router(haystacks_router.router, prefix="/api/haystacks", tags=["haystacks"])
app.include_router(settings_router.router, prefix="/api/settings", tags=["settings"])
app.include_router(ws_router, tags=["websocket"])


@app.get("/api/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok", "version": "0.1.0"}


@app.exception_handler(ValueError)
async def value_error_handler(request: object, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.exception_handler(Exception)
async def general_error_handler(request: object, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


# Serve built SvelteKit frontend (must come after API routes)
if _FRONTEND_BUILD.exists():
    app.mount("/_app", StaticFiles(directory=str(_FRONTEND_BUILD / "_app")), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_frontend(full_path: str) -> FileResponse:
        """Serve the SvelteKit SPA for all non-API routes."""
        candidate = _FRONTEND_BUILD / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_BUILD / "index.html"))
