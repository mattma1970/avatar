"""FastAPI app: health endpoint + the avatar WebSocket."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from .agent.trace import configure_trace_logging
from .arkit import ARKIT_SHAPES
from .config import settings
from .facesource import get_face_source
from .orchestrator import WsSession
from .rag.books import list_books
from .tts import get_tts
from .tts.voices import voice_list
from .facesource.a2f_styles import (BS_CONTROLS, FACE_CONTROLS,
                                    FACE_PARAM_DEFAULTS, PRESETS, STYLE_META,
                                    load_custom_styles, save_custom_style)

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
configure_trace_logging()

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


@app.get("/voices")
async def voices() -> dict:
    """Voice catalog for the UI selector.

    The stub engine has a single tone generator, so it reports no voices and
    the UI hides the dropdown. Voice packs download on first use (a few MB
    each, cached in the models volume) — see app/tts/voices.py.
    """
    if get_tts().name != "kokoro":
        return {"engine": "stub", "default": "", "voices": []}
    return {"engine": "kokoro", "default": settings.tts_voice,
            "voices": voice_list()}


@app.get("/books")
async def books() -> list:
    """Catalog of ingested books for the UI selector (AVA-36/38).

    One entry per ingested .docx: slug, title, chunk_count, ingested_at
    (UTC ISO), embedding_model — read from the ingest-written manifest
    (``app.rag.books.list_books``). Empty list when nothing is ingested
    (or the manifest is missing/corrupt — the backend never crashes on
    the catalog).
    """
    return list_books()


@app.get("/styles")
async def styles() -> dict:
    """A2F actors (builtin presets + saved custom actors) + tuning controls.

    Only meaningful when the NIM is the active face source (the presets and
    controls ride on its per-request gRPC header); otherwise empty and the
    UI hides the dropdown and panel. The default is the startup A2F_STYLE
    (server YAML = claire when unset). `styles[].params` are the actor's
    face-param values and `bs_params` its blendshape multipliers (the panel
    initializes its sliders from them); `controls` is the slider catalog.
    Custom actors are saved via POST /styles (tuning panel "Save as actor").
    """
    if not get_face_source().name.startswith("audio2face-3d-nim"):
        return {"styles": []}
    default = settings.a2f_style if (settings.a2f_style in PRESETS
                                     or settings.a2f_style in load_custom_styles()) \
        else "claire"
    styles = []
    for pid in PRESETS:
        params = dict(FACE_PARAM_DEFAULTS)
        params.update(PRESETS[pid])
        styles.append({"id": pid, "base": pid, "params": params,
                       "bs_params": {}, "custom": False, **STYLE_META[pid]})
    for slug, c in load_custom_styles().items():
        params = dict(FACE_PARAM_DEFAULTS)
        params.update(PRESETS.get(c["base"], {}))
        params.update(c["face_params"])
        styles.append({"id": slug, "base": c["base"], "label": c["label"],
                       "note": f"custom · based on {c['base']}",
                       "params": params, "bs_params": c["bs_multipliers"],
                       "custom": True})
    return {"default": default, "styles": styles,
            "controls": {"face_params": FACE_CONTROLS,
                         "bs_multipliers": BS_CONTROLS,
                         "bs_default": 1.0}}


@app.post("/styles")
async def save_style(payload: dict) -> dict:
    """Save the tuning panel's current slider state as a named custom actor.

    Body: {name, base?, face_params: {...}, bs_multipliers: {...}} — values
    are clamped to the control catalog; unknown keys/names are rejected.
    Overwrites an existing actor with the same id. Actors are stored as
    JSON in A2F_CUSTOM_STYLES_DIR (./custom-styles on the host) and become
    selectable in the Actor dropdown (and valid as A2F_STYLE).
    """
    try:
        entry = save_custom_style(str(payload.get("name", "")),
                                  payload.get("base"),
                                  payload.get("face_params"),
                                  payload.get("bs_multipliers"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TypeError as exc:
        raise HTTPException(status_code=400,
                            detail=f"bad payload: {exc}") from exc
    return {"saved": entry}


@app.websocket("/ws")
async def avatar_ws(ws: WebSocket) -> None:
    await WsSession(ws).run()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
