"""Kokoro TTS engine (optional heavy dependency).

Requires:  pip install kokoro "misaki[en]" soundfile
Model:    hexgrad/Kokoro-82M (~330 MB, downloaded to a local cache on first use)

This is the production TTS path. It is imported lazily so the spike runs with
zero downloads when only the stub engine is needed.

NOTE: Kokoro's frontend (misaki) can also emit phoneme strings + timings. When
you wire real lip-sync quality into the rule-based path, that is where to get
phoneme timing from instead of the naive grapheme heuristic in facesource/.
"""

from __future__ import annotations

import io
import logging
import wave

import numpy as np

from .base import SentenceAudio, WordSpan

log = logging.getLogger(__name__)

# Tokens whose "phonemes" are punctuation only carry no mouth movement.
_PUNCT_CHARS = set(".,;:!?…'\"`\u2013\u2014-()[]{} \t\n")


class KokoroTTS:
    name = "kokoro"

    def __init__(self, sample_rate: int = 24000, voice: str = "af_heart", speed: float = 1.0):
        # Lazy, expensive import: raises ImportError if kokoro is not installed.
        from kokoro import KPipeline  # type: ignore

        self.sample_rate = sample_rate
        self.voice = voice
        self.speed = speed
        # kokoro 0.9.4: the ~330 MB weights are cached by huggingface_hub under
        # $HF_HOME — compose sets HF_HOME=/models/hf (the models volume), so the
        # download survives rebuilds. device=None -> CUDA if present, else CPU.
        self._pipeline = KPipeline(lang_code="a")  # 'a' = American English

    def synthesize(self, sentence: str, voice: str | None = None) -> SentenceAudio:
        # Per-request voice override: KPipeline takes the voice per call and
        # caches loaded packs (unknown ids raise on load, so the orchestrator
        # validates against the catalog before we get here).
        v = voice or self.voice
        chunks: list[np.ndarray] = []
        words: list[WordSpan] = []
        offset_ms = 0.0  # misaki timestamps are relative to each streamed chunk
        for res in self._pipeline(sentence, voice=v, speed=self.speed):
            _graphemes, _phonemes, audio = res
            chunk = np.asarray(audio, dtype=np.float32)
            chunks.append(chunk)
            # misaki attaches real per-word timestamps (seconds) + IPA to each
            # token; join_timestamps has already run by the time we see them.
            # Dropped tokens: punctuation-only, degenerate spans, and
            # UNALIGNED tokens (misaki leaves some start/end_ts None —
            # happens with quotes/numbers/ITN text, common in LLM output;
            # found live 2026-12-24: float(None) killed a chat utterance).
            # Word timing is best-effort metadata (the NIM path ignores it;
            # phoneme sources fall back to heuristics) — it must NEVER fail
            # the utterance, so the whole loop is guarded.
            try:
                for tok in (getattr(res, "tokens", None) or []):
                    ph = (tok.phonemes or "").strip()
                    if not ph or all(ch in _PUNCT_CHARS for ch in ph):
                        continue
                    if tok.start_ts is None or tok.end_ts is None:
                        continue
                    start = float(tok.start_ts) * 1000.0 + offset_ms
                    end = float(tok.end_ts) * 1000.0 + offset_ms
                    if end <= start:
                        continue
                    words.append(WordSpan(text=tok.text, start_ms=start,
                                          end_ms=end, phonemes=ph))
            except Exception:
                log.warning("word timing failed for one chunk; "
                            "continuing without it", exc_info=True)
            offset_ms += len(chunk) * 1000.0 / self.sample_rate
        if not chunks:
            raise RuntimeError(f"Kokoro produced no audio for: {sentence!r}")
        samples = np.concatenate(chunks)
        words = words or None

        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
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
            duration_ms=len(pcm) * 1000.0 / self.sample_rate,
            words=words,
        )
