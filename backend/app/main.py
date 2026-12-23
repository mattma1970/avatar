"""FastAPI app: health endpoint + the avatar WebSocket."""

from __future__ import annotations

import logging

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from .arkit import ARKIT_SHAPES
from .config import settings
from .facesource import get_face_source
from .orchestrator import WsSession
from .tts import get_tts

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

app = FastAPI(title="Avatar Spike Backend", version="0.1.0")

# Dev spike: allow any origin. Lock this down before anything real.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "tts": get_tts().name,
        "face_source": get_face_source().name,
        "shapes": len(ARKIT_SHAPES),
        "sample_rate": settings.sample_rate,
        "face_fps": settings.face_fps,
    }


@app.websocket("/ws")
async def avatar_ws(ws: WebSocket) -> None:
    await WsSession(ws).run()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
