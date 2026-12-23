"""Audio2Face-3D face source via an out-of-process bridge binary.

The NVIDIA Audio2Face-3D SDK is C++/CUDA; we keep it OUT of the FastAPI process
(crash isolation, independent GPU stack, no Python binding pain). The bridge
contract is deliberately tiny:

    a2f_bridge --wav <path.wav> --shapes arkit52 --jsonl

stdout, one JSON object per line, in ARKIT_SHAPES order:
    {"t_ms": 0.0, "w": [0.0, 0.13, ... 52 floats ...]}

Building the binary: see backend/a2f-helper/README.md. Point A2F_BRIDGE_PATH at
it and set FACE_SOURCE=a2f (or leave auto). If the bridge is missing or fails,
the factory falls back to the rule-based source (FALLBACK_ON_ERROR=1).

Alternative production path: NVIDIA's containerized NIM exposes a streaming
HTTP/gRPC blendshape API. If you prefer that, implement the same FaceSignalSource
protocol against it (feed PCM chunks, collect frames) — no other code changes.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile

from ..arkit import ARKIT_SHAPES
from ..tts.base import SentenceAudio
from .base import FaceFrame, FaceSourceUnavailable

log = logging.getLogger(__name__)


class A2FBridgeSource:
    name = "audio2face-3d-bridge"

    def __init__(self, bridge_path: str, timeout_s: float = 180.0):
        if not bridge_path or not os.path.exists(bridge_path):
            raise FaceSourceUnavailable(f"A2F bridge not found at {bridge_path!r}")
        self.bridge_path = bridge_path
        self.timeout_s = timeout_s

    def generate(self, text: str, audio: SentenceAudio) -> list[FaceFrame]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(audio.wav_bytes)
            wav_path = fh.name
        try:
            proc = subprocess.run(
                [self.bridge_path, "--wav", wav_path, "--shapes", "arkit52", "--jsonl"],
                capture_output=True, text=True, timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise FaceSourceUnavailable("A2F bridge timed out") from exc
        finally:
            try:
                os.unlink(wav_path)
            except OSError:
                pass

        if proc.returncode != 0:
            tail = (proc.stderr or "").strip()[-400:]
            raise FaceSourceUnavailable(f"A2F bridge exited {proc.returncode}: {tail}")

        frames: list[FaceFrame] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                w = [float(x) for x in obj["w"]]
            except (ValueError, KeyError, TypeError) as exc:
                raise FaceSourceUnavailable(f"A2F bridge emitted bad JSONL: {exc}") from exc
            if len(w) != len(ARKIT_SHAPES):
                raise FaceSourceUnavailable(
                    f"A2F bridge emitted {len(w)} weights, expected {len(ARKIT_SHAPES)}")
            frames.append(FaceFrame(
                t_ms=float(obj["t_ms"]),
                weights=[min(max(x, 0.0), 1.0) for x in w],
            ))

        if not frames:
            raise FaceSourceUnavailable("A2F bridge emitted no frames")
        log.info("A2F produced %d frames for %r", len(frames), text[:40])
        return frames
