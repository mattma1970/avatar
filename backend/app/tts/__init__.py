"""TTS engine factory + sentence splitting."""

from __future__ import annotations

import logging
import re

from ..config import settings
from .base import SentenceAudio, TTSEngine
from .stub_tts import StubTTS

log = logging.getLogger(__name__)

__all__ = ["TTSEngine", "SentenceAudio", "get_tts", "split_sentences"]

_tts_cache: TTSEngine | None = None


def split_sentences(text: str, max_len: int = 140) -> list[str]:
    """Split on terminal punctuation; further split long segments at pauses.

    Short sentences keep time-to-first-audio low (the agent UX streams per
    sentence) and keep the A2F input window short.
    """
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    out: list[str] = []
    for part in parts:
        if len(part) <= max_len:
            out.append(part)
            continue
        subs = [s.strip() for s in re.split(r"[,;\u2014]\s*", part) if s.strip()]
        buf = ""
        for s in subs:
            if len(buf) + len(s) + 1 <= max_len:
                buf = (buf + " " + s).strip()
            else:
                if buf:
                    out.append(buf)
                buf = s
        if buf:
            out.append(buf)
    return out


def get_tts() -> TTSEngine:
    """Resolve the configured TTS engine, falling back to the stub in 'auto' mode."""
    global _tts_cache
    if _tts_cache is not None:
        return _tts_cache

    engine = settings.tts_engine.lower()
    if engine in ("auto", "kokoro"):
        try:
            from .kokoro_tts import KokoroTTS

            _tts_cache = KokoroTTS(sample_rate=settings.sample_rate,
                                   voice=settings.tts_voice)
            log.info("TTS engine: kokoro")
            return _tts_cache
        except Exception as exc:  # ImportError, model download failure, ...
            if engine == "kokoro":
                raise
            log.warning("kokoro unavailable (%s); falling back to stub TTS", exc)

    _tts_cache = StubTTS(sample_rate=settings.sample_rate)
    log.info("TTS engine: stub")
    return _tts_cache
