"""Per-utterance face-animation dumps for offline quality comparison (debug).

Enabled by setting FACE_DUMP_DIR (empty = off). One JSON per utterance:

  {schema, utt_id, ts, source, text, sample_rate, face_fps,
   sentences: [{index, text, offset_ms, duration_ms, sample_rate,
                wav_b64, words: [[text, start_ms, end_ms, phonemes]] | null,
                frames: [[t_ms, [52 weights]], ...]}]}

Frames are sentence-relative (same convention as the wire protocol); the
per-sentence offset_ms reconstructs utterance time.

Dumping must never break a live session: every failure is logged and
swallowed. scripts/face_report.py turns dumps into the quality metrics
(shape activity, peaks, jawOpen vs audio envelope); scripts/dump_utterance.py
records them offline through the same code path as the live server.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from pathlib import Path

from .config import settings

log = logging.getLogger(__name__)

SCHEMA = 1


class UtteranceDump:
    """Collects one utterance's audio + face frames and writes them out."""

    def __init__(self, utt_id: str, text: str, source: str,
                 dump_dir: str | None = None):
        self._dir = Path(dump_dir if dump_dir is not None
                         else settings.face_dump_dir)
        self._utt: dict = {
            "schema": SCHEMA,
            "utt_id": utt_id,
            "ts": time.strftime("%Y%m%dT%H%M%S", time.localtime()),
            "source": source,
            "text": text,
            "sample_rate": settings.sample_rate,
            "face_fps": settings.face_fps,
            "sentences": [],
        }

    @classmethod
    def create(cls, utt_id: str, text: str, source: str) -> "UtteranceDump | None":
        """Live-session factory: None (dumping off) unless FACE_DUMP_DIR is set."""
        if not settings.face_dump_dir:
            return None
        return cls(utt_id, text, source)

    def add_sentence(self, index: int, text: str, offset_ms: float,
                     duration_ms: float, wav_bytes: bytes, words, frames) -> None:
        try:
            self._utt["sentences"].append({
                "index": index,
                "text": text,
                "offset_ms": round(float(offset_ms), 1),
                "duration_ms": round(float(duration_ms), 1),
                "sample_rate": settings.sample_rate,
                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                "words": [[w.text, round(w.start_ms, 1), round(w.end_ms, 1),
                           w.phonemes] for w in words] if words else None,
                "frames": [[round(f.t_ms, 1), [round(x, 4) for x in f.weights]]
                           for f in frames],
            })
        except Exception:  # never let dumping kill a session
            log.warning("face dump: failed to record sentence %d", index,
                        exc_info=True)

    def write(self) -> Path | None:
        """Write the dump file; returns its path or None on failure."""
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            path = self._dir / f"{self._utt['ts']}_{self._utt['utt_id']}.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._utt))
            tmp.replace(path)
            log.info("face dump: %s (%d sentence(s), source=%s)", path,
                     len(self._utt["sentences"]), self._utt["source"])
            return path
        except Exception:
            log.warning("face dump: failed to write", exc_info=True)
            return None
