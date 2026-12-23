"""TTS seam: one Protocol, swappable implementations.

Engines must be usable from a worker thread (blocking is fine; the orchestrator
runs them via run_in_threadpool).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class WordSpan:
    """A word's real position in the synthesized audio (from Kokoro/misaki).

    `phonemes` is the word's IPA transcription without inter-phoneme spaces
    (e.g. 'w\u0288\u0279ld'); the face source segments and times it within
    [start_ms, end_ms]. Timings are sentence-relative.
    """
    text: str
    start_ms: float
    end_ms: float
    phonemes: str


@dataclass
class SentenceAudio:
    """One synthesized sentence: full 16-bit PCM mono WAV + its duration."""
    index: int
    text: str
    sample_rate: int
    wav_bytes: bytes
    duration_ms: float
    # Real per-word timings + IPA when the TTS engine provides them. Optional:
    # engines without alignment (e.g. the stub) leave this None and phoneme
    # face sources fall back to their heuristic path.
    words: list[WordSpan] | None = None


class TTSEngine(Protocol):
    name: str

    def synthesize(self, sentence: str) -> SentenceAudio:
        """Synthesize one sentence to WAV. Raises on failure."""
        ...
