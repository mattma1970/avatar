"""Face-signal seam: one Protocol, swappable implementations.

A source turns (text, synthesized audio) into timestamped ARKit weight frames.
Frames are sentence-relative; the orchestrator offsets them to utterance time.
The client never knows which source produced them — that is the point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..arkit import ARKIT_SHAPES
from ..tts.base import SentenceAudio


class FaceSourceUnavailable(RuntimeError):
    """Raised when a configured face source cannot run (e.g. A2F bridge missing)."""


@dataclass
class FaceFrame:
    t_ms: float          # ms from sentence start
    weights: list[float]  # dense vector aligned to arkit.ARKIT_SHAPES (52)


class FaceSignalSource(Protocol):
    name: str

    def generate(self, text: str, audio: SentenceAudio) -> list[FaceFrame]:
        """Produce face frames for one sentence. Raises FaceSourceUnavailable."""
        ...

    # Optional capabilities (duck-typed by the orchestrator, never required):
    #   generate_stream(text, audio) -> batches of frames as produced
    #     (Level 1 streaming; whole-batch generate() is the collector).
    #   set_style(preset) -> switch motion style for subsequent streams
    #     (NIM per-request face params; raises ValueError on unknown names).


def neutral_frame(t_ms: float = 0.0) -> FaceFrame:
    return FaceFrame(t_ms=t_ms, weights=[0.0] * len(ARKIT_SHAPES))
