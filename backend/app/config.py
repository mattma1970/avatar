"""Configuration via environment variables (12-factor: no config files)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # TTS_ENGINE: "auto" | "stub" | "kokoro"
    tts_engine: str = os.getenv("TTS_ENGINE", "auto")
    # Default Kokoro voice pack (overridable per request from the UI; see
    # app/tts/voices.py for the catalog).
    tts_voice: str = os.getenv("TTS_VOICE", "af_heart")
    # FACE_SOURCE: "auto" | "rule" | "a2f"
    face_source: str = os.getenv("FACE_SOURCE", "auto")
    # Path to the compiled Audio2Face-3D bridge binary (see a2f-helper/README.md).
    a2f_bridge_path: str = os.getenv("A2F_BRIDGE_PATH", "")
    # Option A: containerized Audio2Face-3D NIM (gRPC). Proto must be vendored.
    a2f_nim_url: str = os.getenv("A2F_NIM_URL", "")
    a2f_nim_proto: str = os.getenv("A2F_NIM_PROTO", "proto/a2f3d.proto")
    # Per-request expressiveness (see app/facesource/a2f_styles.py): named
    # preset (claire/mark/james) sent on every stream header — empty = send
    # nothing and let the NIM's serving YAML defaults apply. Optional
    # comma-separated key=value overrides merged on top of the preset.
    a2f_style: str = os.getenv("A2F_STYLE", "")
    a2f_face_params: str = os.getenv("A2F_FACE_PARAMS", "")
    # Custom actor storage: dir of <slug>.json files (one per actor saved
    # from the UI tuning panel). Empty = saving disabled. Mounted dir in
    # compose (./custom-styles -> /custom-styles) so actors survive
    # rebuilds and live in the repo.
    a2f_custom_styles_dir: str = os.getenv("A2F_CUSTOM_STYLES_DIR", "")
    sample_rate: int = int(os.getenv("SAMPLE_RATE", "24000"))
    face_fps: int = int(os.getenv("FACE_FPS", "30"))
    # If the configured face source fails, fall back to the rule-based source
    # instead of erroring the utterance.
    fallback_on_error: bool = _bool("FALLBACK_ON_ERROR", True)
    # Debug: per-utterance face dumps for offline quality comparison
    # (scripts/face_report.py). Empty = off.
    face_dump_dir: str = os.getenv("FACE_DUMP_DIR", "")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()
