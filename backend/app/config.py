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
    # FACE_SOURCE: "auto" | "rule" | "a2f"
    face_source: str = os.getenv("FACE_SOURCE", "auto")
    # Path to the compiled Audio2Face-3D bridge binary (see a2f-helper/README.md).
    a2f_bridge_path: str = os.getenv("A2F_BRIDGE_PATH", "")
    # Option A: containerized Audio2Face-3D NIM (gRPC). Proto must be vendored.
    a2f_nim_url: str = os.getenv("A2F_NIM_URL", "")
    a2f_nim_proto: str = os.getenv("A2F_NIM_PROTO", "proto/a2f3d.proto")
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
