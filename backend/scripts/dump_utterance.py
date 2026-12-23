"""Offline per-utterance face dump through the SAME code path as the live server.

Records one utterance (TTS -> face source -> frames) to a dump JSON without a
server or browser. This is the A/B measurement tool for the lip-sync quality
comparison; ground rules: same test sentence every time, first recording is
the baseline.

Run from the backend/ directory (or inside the backend container):

  # phoneme baseline (current default face source):
  python scripts/dump_utterance.py --label phoneme
  # NIM run against the SAME audio (no re-synthesis -> apples-to-apples):
  python scripts/dump_utterance.py --label nim --source nim --reuse <baseline.json>

Face source selection mirrors the factory: --source auto honors
FACE_SOURCE/A2F_NIM_URL env (with fallback); --source phoneme|rule picks that
source directly; --source nim requires A2F_NIM_URL and FAILS LOUDLY on error
(this script exists to measure, not to degrade).
"""

from __future__ import annotations

import argparse
import sys
import uuid
import wave
import io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import protocol as P  # noqa: F401  (import order sanity, same as smoke_test)
from app.config import settings
from app.facedump import UtteranceDump
from app.tts import get_tts, split_sentences
from app.tts.base import SentenceAudio, WordSpan

# Ground rule: every A/B comparison uses this same sentence.
DEFAULT_TEXT = "The five boxing wizards jump quickly over the lazy dog."


def _source(name: str):
    """Resolve the face source by name (auto = the live factory, with fallback)."""
    if name == "auto":
        from app.facesource import get_face_source
        return get_face_source()
    if name == "rule":
        from app.facesource.rule_based import RuleBasedSource
        return RuleBasedSource(fps=settings.face_fps)
    if name == "phoneme":
        from app.facesource.phoneme_face import PhonemeFaceSource
        return PhonemeFaceSource(fps=settings.face_fps)
    if name == "nim":
        from app.facesource.a2f_nim import A2FNimSource
        from app.facesource.base import FaceSourceUnavailable
        if not settings.a2f_nim_url:
            raise SystemExit("A2F_NIM_URL is not set; cannot use --source nim")
        return A2FNimSource(settings.a2f_nim_url, settings.a2f_nim_proto)
    raise SystemExit(f"unknown source: {name!r}")


def _reused_sentences(dump_path: Path) -> list[SentenceAudio]:
    """Rebuild SentenceAudio list (audio + word timings) from a previous dump."""
    import base64
    import json

    data = json.loads(dump_path.read_text())
    out: list[SentenceAudio] = []
    for rec in data["sentences"]:
        words = None
        if rec.get("words"):
            words = [WordSpan(text=t, start_ms=s, end_ms=e, phonemes=p)
                     for t, s, e, p in rec["words"]]
        wav = base64.b64decode(rec["wav_b64"])
        with wave.open(io.BytesIO(wav), "rb") as w:  # sanity: must parse
            assert w.getnframes() > 0, "reused WAV is empty"
        out.append(SentenceAudio(index=rec["index"], text=rec["text"],
                                 sample_rate=rec.get("sample_rate", settings.sample_rate),
                                 wav_bytes=wav, duration_ms=rec["duration_ms"],
                                 words=words))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--text", default=DEFAULT_TEXT,
                    help="sentence to speak (default: the standard comparison sentence)")
    ap.add_argument("--label", default=None,
                    help="name tag for the utt_id (e.g. phoneme / nim)")
    ap.add_argument("--source", default="auto", choices=["auto", "phoneme", "rule", "nim"])
    ap.add_argument("--reuse", type=Path, default=None,
                    help="replay this dump's sentence audio + timings through the "
                         "current source (guarantees identical A/B audio)")
    ap.add_argument("--out", type=Path, default=None,
                    help="dump dir (default: FACE_DUMP_DIR or <repo>/dumps)")
    args = ap.parse_args()

    out_dir = args.out or settings.face_dump_dir or \
        str(Path(__file__).resolve().parents[2] / "dumps")
    utt_id = f"{args.label or args.source}-{uuid.uuid4().hex[:6]}"

    face = _source(args.source)
    sentences: list[str]
    audio_list: list[SentenceAudio]

    if args.reuse:
        audio_list = _reused_sentences(args.reuse)
        sentences = [a.text for a in audio_list]
        text = " ".join(sentences)
        print(f"reusing {len(sentences)} sentence(s) from {args.reuse}")
    else:
        tts = get_tts()
        text = args.text
        sentences = split_sentences(text)
        if not sentences:
            raise SystemExit("nothing to speak")
        audio_list = [tts.synthesize(s) for s in sentences]
        print(f"tts={tts.name} synthesized {len(sentences)} sentence(s)")

    dump = UtteranceDump(utt_id, text, face.name, dump_dir=str(out_dir))
    offset_ms = 0.0
    total = 0
    for i, (sentence, audio) in enumerate(zip(sentences, audio_list)):
        frames = face.generate(sentence, audio)  # loud failure: this is measurement
        dump.add_sentence(i, sentence, offset_ms, audio.duration_ms,
                          audio.wav_bytes, audio.words, frames)
        offset_ms += audio.duration_ms
        total += len(frames)
        print(f"  sentence {i}: {audio.duration_ms:.0f} ms, {len(frames)} frames")

    path = dump.write()
    if not path:
        raise SystemExit("dump failed to write")
    print(f"face source: {face.name}")
    print(f"{total} frames -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
