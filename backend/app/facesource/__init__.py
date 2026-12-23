"""Face-signal source factory (the second pluggable seam)."""

from __future__ import annotations

import logging

from ..config import settings
from .a2f_bridge import A2FBridgeSource
from .a2f_nim import A2FNimSource
from .base import FaceFrame, FaceSignalSource, FaceSourceUnavailable, neutral_frame
from .phoneme_face import PhonemeFaceSource
from .rule_based import RuleBasedSource

log = logging.getLogger(__name__)

__all__ = ["FaceSignalSource", "FaceFrame", "FaceSourceUnavailable",
           "get_face_source", "RuleBasedSource", "PhonemeFaceSource",
           "A2FBridgeSource", "A2FNimSource"]

_cache: FaceSignalSource | None = None


def get_face_source() -> FaceSignalSource:
    """Resolve the configured face source with graceful fallback to rule-based."""
    global _cache
    if _cache is not None:
        return _cache

    want = settings.face_source.lower()
    if want in ("auto", "a2f") and settings.a2f_nim_url:
        try:
            _cache = A2FNimSource(settings.a2f_nim_url, settings.a2f_nim_proto)
            log.info("face source: %s", _cache.name)
            return _cache
        except Exception as exc:
            if want == "a2f" and not settings.fallback_on_error:
                raise
            log.warning("A2F NIM unavailable (%s); falling back", exc)

    if want in ("auto", "a2f") and settings.a2f_bridge_path:
        try:
            _cache = A2FBridgeSource(settings.a2f_bridge_path)
            log.info("face source: %s", _cache.name)
            return _cache
        except Exception as exc:
            if want == "a2f" and not settings.fallback_on_error:
                raise
            log.warning("A2F unavailable (%s); falling back", exc)

    if want == "rule":
        _cache = RuleBasedSource(fps=settings.face_fps)
    else:
        # auto / phoneme / a2f-without-bridge: phoneme-timed ARKit, falling
        # back per-sentence to the grapheme heuristic when the TTS engine
        # provides no word timings (e.g. the stub).
        _cache = PhonemeFaceSource(fps=settings.face_fps)
    log.info("face source: %s", _cache.name)
    return _cache
