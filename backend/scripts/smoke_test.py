"""End-to-end smoke test WITHOUT a server or any models.

Exercises: sentence splitting -> stub TTS -> rule-based face source -> protocol
message builders. Verifies the WAV is parseable, frames are monotonic, weight
vectors are well-formed, and the mouth actually moves (jawOpen varies).

Run:  python scripts/smoke_test.py   (from the backend/ directory)
"""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import protocol as P
from app.arkit import ARKIT_SHAPES, weights_to_vector
from app.arkit import ARKIT_INDEX
from app.facesource.rule_based import RuleBasedSource
from app.tts import split_sentences
from app.tts.stub_tts import StubTTS


def main() -> int:
    failures: list[str] = []

    def check(cond: bool, label: str) -> None:
        print(("PASS" if cond else "FAIL"), "-", label)
        if not cond:
            failures.append(label)

    # --- shape list sanity ---
    check(len(ARKIT_SHAPES) == 52, "52 ARKit shapes defined")
    check(len(set(ARKIT_SHAPES)) == 52, "shape names unique")
    vec = weights_to_vector({"jawOpen": 0.7, "bogusShape": 1.0})
    check(len(vec) == 52 and abs(vec[ARKIT_SHAPES.index("jawOpen")] - 0.7) < 1e-9,
          "weights_to_vector maps correctly and ignores unknown shapes")

    # --- sentence splitting ---
    sents = split_sentences("Hello there! How are you doing today? I am fine, thanks.")
    check(len(sents) == 3, f"sentence splitting (got {len(sents)}: {sents})")

    # --- stub TTS ---
    tts = StubTTS(sample_rate=24000)
    sa = tts.synthesize(sents[0])
    with wave.open(io.BytesIO(sa.wav_bytes), "rb") as w:
        check(w.getnchannels() == 1 and w.getsampwidth() == 2 and w.getframerate() == 24000,
              "stub TTS emits valid mono 16-bit 24 kHz WAV")
        check(abs(w.getnframes() * 1000.0 / 24000 - sa.duration_ms) < 5.0,
              "WAV frame count matches reported duration_ms")

    # --- rule-based face source ---
    src = RuleBasedSource(fps=30)
    frames = src.generate(sents[0], sa)
    check(len(frames) > 5, f"face frames produced ({len(frames)})")

    # --- phoneme-timed face source (real word timings -> ARKit-52) ---
    from app.facesource.phoneme_face import PhonemeFaceSource
    from app.tts.base import SentenceAudio, WordSpan
    pw = [WordSpan(text="aaa", start_ms=0.0, end_ms=300.0, phonemes="\u0251\u0251\u0251"),
          WordSpan(text="mmm", start_ms=300.0, end_ms=500.0, phonemes="mm"),
          WordSpan(text=".", start_ms=500.0, end_ms=600.0, phonemes="."),]
    sa = SentenceAudio(index=0, text="aaa mmm.", sample_rate=24000,
                       wav_bytes=b"", duration_ms=1000.0, words=pw)
    pfs = PhonemeFaceSource(fps=30)
    pf = pfs.generate("aaa mmm.", sa)
    check(len(pf) > 20, f"phoneme frames produced ({len(pf)})")
    ji = ARKIT_INDEX["jawOpen"]
    vowel_jaw = max((f.weights[ji] for f in pf if f.t_ms < 300.0), default=0.0)
    tail_jaw = max((f.weights[ji] for f in pf if f.t_ms > 700.0), default=0.0)
    check(vowel_jaw > 0.3, f"open vowel drives jawOpen ({vowel_jaw:.2f})")
    check(tail_jaw < 0.10, f"trailing silence stays still ({tail_jaw:.2f})")
    sa_nw = SentenceAudio(index=0, text="hello world", sample_rate=24000,
                          wav_bytes=b"", duration_ms=500.0, words=None)
    check(len(pfs.generate("hello world", sa_nw)) > 5,
          "phoneme source falls back to rule-based without word timings")
    check(all(len(f.weights) == 52 for f in frames), "every frame is a 52-vector")
    check(all(0.0 <= x <= 1.0 for f in frames for x in f.weights), "weights clamped to [0,1]")
    check(all(frames[i].t_ms <= frames[i + 1].t_ms for i in range(len(frames) - 1)),
          "frame timestamps monotonic")
    jaw = [f.weights[ARKIT_SHAPES.index("jawOpen")] for f in frames]
    check(max(jaw) > 0.2, f"jaw actually opens (max jawOpen = {max(jaw):.2f})")
    check(jaw[-1] < max(jaw), "jaw decays toward the end (no pop at utterance end)")

    # --- protocol builders ---
    msg = P.sentence_msg("u1", 0, sa.duration_ms, sa.wav_bytes)
    check(msg["type"] == "sentence" and isinstance(msg["audio_b64"], str), "sentence_msg builds")
    fmsg = P.face_batch_msg("u1", [(f.t_ms, f.weights) for f in frames[:3]])
    check(len(fmsg["frames"]) == 3 and len(fmsg["frames"][0][1]) == 52, "face_batch_msg builds")

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
