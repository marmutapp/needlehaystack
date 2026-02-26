"""WebSocket manager for real-time experiment progress streaming."""
from __future__ import annotations
import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)
router = APIRouter()


class ConnectionManager:
    """Manages active WebSocket connections per experiment."""

    def __init__(self) -> None:
        # experiment_id -> list of connected websockets
        self._connections: dict[str, list[WebSocket]] = {}

    async def connect(self, experiment_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        if experiment_id not in self._connections:
            self._connections[experiment_id] = []
        self._connections[experiment_id].append(websocket)
        logger.debug("WebSocket connected for experiment %s", experiment_id)

    def disconnect(self, experiment_id: str, websocket: WebSocket) -> None:
        if experiment_id in self._connections:
            try:
                self._connections[experiment_id].remove(websocket)
            except ValueError:
                pass
            if not self._connections[experiment_id]:
                del self._connections[experiment_id]

    async def broadcast(self, experiment_id: str, data: dict[str, Any]) -> None:
        """Send a JSON message to all clients watching an experiment."""
        if experiment_id not in self._connections:
            return
        message = json.dumps(data, default=str)
        dead: list[WebSocket] = []
        for ws in self._connections[experiment_id]:
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(experiment_id, ws)

    def subscriber_count(self, experiment_id: str) -> int:
        return len(self._connections.get(experiment_id, []))


manager = ConnectionManager()


@router.websocket("/ws/experiments/{experiment_id}/progress")
async def experiment_progress_ws(websocket: WebSocket, experiment_id: str) -> None:
    """WebSocket endpoint for real-time experiment progress.

    Clients connect here to receive progress events as the experiment runs.
    Events are JSON objects with fields:
    - type: "progress" | "complete" | "error"
    - completed_cells: int
    - total_cells: int
    - current_model: str
    - current_context_length: int
    - current_depth: float
    - score: float
    - is_correct: bool
    - elapsed_seconds: float
    - estimated_remaining_seconds: float | null
    """
    await manager.connect(experiment_id, websocket)
    try:
        while True:
            # Keep connection alive, client can send pings
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=30.0)
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # Send keepalive
                await websocket.send_text(json.dumps({"type": "keepalive"}))
    except WebSocketDisconnect:
        manager.disconnect(experiment_id, websocket)
        logger.debug("WebSocket disconnected for experiment %s", experiment_id)
    except Exception as e:
        logger.error("WebSocket error for experiment %s: %s", experiment_id, e)
        manager.disconnect(experiment_id, websocket)
