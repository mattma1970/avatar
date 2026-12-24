"""Stub TTS: audible placeholder voice, zero model downloads.

Generates a soft two-tone pulse burst whose duration is proportional to the text
length, so the whole pipeline (transport, playback sync, face frames) can be
validated without any TTS model. Replace with KokoroTTS for real speech.
"""

from __future__ import annotations

import io
import wave

import numpy as np

from .base import SentenceAudio


class StubTTS:
    name = "stub"

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate

    def synthesize(self, sentence: str, voice: str | None = None) -> SentenceAudio:
        # Single tone generator: the voice override is ignored (kept for
        # Protocol compatibility).
        n_chars = max(len(sentence.strip()), 1)
        dur_s = min(max(0.45 + 0.055 * n_chars, 0.6), 12.0)
        n = int(dur_s * self.sample_rate)
        t = np.arange(n, dtype=np.float64) / self.sample_rate

        # syllable-ish amplitude modulation (~4.2 Hz) + soft attack/release
        env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t)
        edge = np.clip(np.minimum(t, dur_s - t) / 0.05, 0.0, 1.0)
        env *= edge

        tone = 0.35 * np.sin(2 * np.pi * 165 * t) + 0.08 * np.sin(2 * np.pi * 330 * t)
        pcm = (tone * env * 0.5 * 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm.tobytes())

        return SentenceAudio(
            index=0,
            text=sentence,
            sample_rate=self.sample_rate,
            wav_bytes=buf.getvalue(),
            duration_ms=dur_s * 1000.0,
        )
