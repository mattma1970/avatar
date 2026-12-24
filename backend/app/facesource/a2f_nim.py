"""Audio2Face-3D NIM face source (Option A: containerized NIM service).

Speaks the real NIM gRPC contract (vendored protos + nvidia_ace wheel from
NVIDIA/Audio2Face-3D-Samples):

  request  A2FControllerService.ProcessAudioStream(stream AudioStream):
           AudioStreamHeader(audio_header=AudioHeader{PCM, mono, sr, 16-bit})
           then AudioWithEmotion{audio_buffer} chunks, then EndOfAudio.
  response stream AnimationDataStream: header carries SkelAnimationHeader
           .blend_shapes (names, positional, once); AnimationData carries
           SkelAnimation.blend_shape_weights = FloatArrayWithTimeCode
           {time_code, values}.

Level 1 streaming (2026-12-23): the NIM emits blendshape rows WHILE audio is
still being uploaded (it runs ~8x faster than real time — 4.15 s sentence in
~0.5 s), so generate_stream() yields resampled frames incrementally instead
of collecting everything until EndOfAudio. The orchestrator relays each batch
to the client immediately; the mouth then tracks the audio clock from the
first syllable (the old whole-batch relay left it frozen for the NIM round
trip, ~0.3-1.1 s). generate() is the whole-batch API (dump tooling / A/B
measurement) and is now just a collector over generate_stream(); both paths
produce identical frames. The client needs no changes: it samples whatever
frames have arrived at the current audio time and holds the last pose if the
playhead briefly runs past the arriving wavefront.

Degrades to FaceSourceUnavailable so the factory falls back to the phoneme
source; with FACE_SOURCE=a2f and fallback_on_error=false the session fails
loudly instead.
"""

from __future__ import annotations

import logging
import re
from typing import Iterator

from ..arkit import ARKIT_SHAPES
from ..config import settings
from ..tts.base import SentenceAudio
from .a2f_styles import resolve_actor, resolve_style, validate_controls
from .base import FaceFrame, FaceSourceUnavailable

log = logging.getLogger(__name__)

_CHUNK_BYTES = 2400 * 2  # 100 ms of 16-bit mono @24 kHz


class A2FNimSource:
    name = "audio2face-3d-nim"

    def __init__(self, url: str, proto_path: str = "", timeout_s: float = 120.0):
        m = re.match(r"(?:grpc|grpcs)?://([^:/]+):(\d+)", url or "")
        if not m:
            raise FaceSourceUnavailable(f"A2F_NIM_URL malformed: {url!r}")
        try:
            import grpc
            from nvidia_ace.a2f.v1_pb2 import (
                AudioWithEmotion,
                BlendShapeParameters,
                FaceParameters,
            )
            from nvidia_ace.audio.v1_pb2 import AudioHeader
            from nvidia_ace.controller.v1_pb2 import AudioStream, AudioStreamHeader
            from nvidia_ace.services.a2f_controller.v1_pb2_grpc import (
                A2FControllerServiceStub,
            )
        except Exception as exc:  # missing wheel / grpcio
            raise FaceSourceUnavailable(f"NIM client deps missing: {exc}") from exc
        # Per-request expressiveness (experiment 2026-12-24): face params ride
        # on every AudioStreamHeader, so a style can be auditioned/changed
        # without touching the NIM. None = server YAML defaults (old path).
        # The startup style (A2F_STYLE/A2F_FACE_PARAMS) is the default; the
        # live UI can switch it per session via set_style() (orchestrator
        # forwards the speak message's "style" field).
        self.timeout_s = timeout_s
        self._stub = A2FControllerServiceStub(
            grpc.insecure_channel(f"{m.group(1)}:{m.group(2)}"))
        self._AudioStream = AudioStream
        self._AudioStreamHeader = AudioStreamHeader
        self._AudioHeader = AudioHeader
        self._AudioWithEmotion = AudioWithEmotion
        self._FaceParameters = FaceParameters
        self._BlendShapeParameters = BlendShapeParameters
        self._index = {n.lower(): i for i, n in enumerate(ARKIT_SHAPES)}
        # UI tuning-panel overlay (set_controls): layered on top of the
        # active preset/actor; None/empty = actor only. Cleared by sending a
        # speak message without face_params/bs_multipliers.
        self.custom_face_params: dict[str, float] = {}
        self.custom_bs_multipliers: dict[str, float] = {}
        self._style_label: str | None = None
        self.set_style(settings.a2f_style or None)

    def set_style(self, preset: str | None) -> None:
        """Set the actor used for subsequent streams (builtin preset id or
        saved custom actor id; see a2f_styles.resolve_actor).

        None/'' restores the startup default (A2F_STYLE). Raises ValueError
        for unknown names — callers (orchestrator) log and keep the current
        actor. self.name tracks the active actor so dumps and /health
        record which motion produced them.
        """
        eff = (preset or "").strip().lower() or settings.a2f_style
        try:
            actor = resolve_actor(eff)
        except ValueError:
            raise
        if actor is not None:
            self.style_params = actor["face"] or {}
            self.style_bs = dict(actor["bs"])
            self._style_label = actor["label"]
            log.info("A2F actor %s: face=%s bs=%s", self._style_label,
                     self.style_params, self.style_bs)
        else:
            # No named actor: env-only overrides still apply (A2F_FACE_PARAMS
            # without A2F_STYLE), else server YAML defaults.
            env_only = resolve_style("", settings.a2f_face_params)
            self.style_params = env_only or {}
            self.style_bs = {}
            self._style_label = "custom" if env_only else None
        self._refresh_name()

    def set_controls(self, face_params: dict[str, float] | None,
                     bs_multipliers: dict[str, float] | None) -> None:
        """Set the UI tuning overlay for subsequent streams.

        Values must already be validated/clamped (orchestrator runs
        validate_controls). Empty dicts or None clear the overlay — preset
        motion only. Applies on the NEXT sentence (the NIM generates per
        utterance), which the panel states in its hint text.
        """
        self.custom_face_params = dict(face_params or {})
        self.custom_bs_multipliers = dict(bs_multipliers or {})
        self._refresh_name()
        if self.custom_face_params or self.custom_bs_multipliers:
            log.info("A2F tuning overlay: face=%s bs=%s",
                     self.custom_face_params, self.custom_bs_multipliers)

    def _refresh_name(self) -> None:
        base = "audio2face-3d-nim"
        tuned = bool(self.custom_face_params or self.custom_bs_multipliers)
        label = self._style_label or \
            ("custom" if (self.style_params or self.style_bs or tuned) else "")
        if not label:
            self.name = base
        else:
            if tuned:
                label += "+tuned"
            self.name = f"{base}[{label}]"

    # -- protocol ---------------------------------------------------------
    def _requests(self, pcm: bytes, sr: int) -> Iterator:
        A = self._AudioStream
        # Actor params (builtin preset or saved custom actor) overlaid with
        # the UI tuning panel (overlay wins per key); blendshape multipliers
        # = actor bs ∪ overlay. Sent per stream — changes apply next sentence.
        float_params = dict(self.style_params)
        float_params.update(self.custom_face_params)
        bs_params = dict(self.style_bs)
        bs_params.update(self.custom_bs_multipliers)
        header_kw = {}
        if float_params:
            header_kw["face_params"] = self._FaceParameters(
                float_params=float_params)
        if bs_params:
            header_kw["blendshape_params"] = self._BlendShapeParameters(
                bs_weight_multipliers=bs_params)
        yield A(audio_stream_header=self._AudioStreamHeader(
            audio_header=self._AudioHeader(
                audio_format=self._AudioHeader.AUDIO_FORMAT_PCM,
                channel_count=1,
                samples_per_second=sr,
                bits_per_sample=16),
            **header_kw))
        for i in range(0, len(pcm), _CHUNK_BYTES):
            yield A(audio_with_emotion=self._AudioWithEmotion(
                audio_buffer=pcm[i:i + _CHUNK_BYTES]))
        yield A(end_of_audio=A.EndOfAudio())

    # -- streaming core ---------------------------------------------------
    def generate_stream(self, text: str,
                        audio: SentenceAudio) -> Iterator[list[FaceFrame]]:
        """Yield dense face frames in batches as the NIM produces them.

        Frame semantics are identical to the whole-batch path: frames at
        settings.face_fps; the frame at time t carries the last row with
        time_code <= t + 1e-6 (zeros before the first row); after the final
        row the last pose is held through the sentence end plus one frame.
        Batches are consecutive, time-ordered and non-empty; rows arriving
        out of order (never observed) are dropped with a warning, because
        already-yielded frames cannot be retracted.
        """
        pcm = _wav_pcm(audio.wav_bytes)
        fps = float(settings.face_fps)
        n_shapes = len(ARKIT_SHAPES)

        idx: list[int] | None = None      # NIM blendshape name -> ARKit index
        buffered: list[tuple[float, list[float]]] = []  # rows seen pre-header
        cur = [0.0] * n_shapes            # weights of the last applied row
        next_i = 0                        # next frame index to emit (t = i/fps)
        last_row_t = -1.0
        applied = 0
        dropped = 0

        def emit_until(t_bound: float) -> list[FaceFrame]:
            """Finalize every frame with t < t_bound (its rows are all applied)."""
            nonlocal next_i
            out: list[FaceFrame] = []
            while next_i / fps < t_bound - 1e-6:
                out.append(FaceFrame(t_ms=next_i * 1000.0 / fps,
                                     weights=list(cur)))
                next_i += 1
            return out

        def apply_row(row: tuple[float, list[float]]) -> None:
            nonlocal last_row_t, applied
            for k, v in zip(idx, row[1]):
                if 0 <= k < n_shapes:
                    cur[k] = v
            last_row_t = row[0]
            applied += 1

        def feed(rows: list[tuple[float, list[float]]]) -> list[FaceFrame]:
            """Apply time-sorted rows; return the frames they finalize."""
            nonlocal buffered, dropped
            out: list[FaceFrame] = []
            if idx is None:
                buffered.extend(rows)     # header not seen yet (defensive)
                return out
            if buffered:                  # flush rows that predate the header
                pre, buffered = buffered, []
                pre.sort(key=lambda r: r[0])
                for row in pre:
                    out.extend(emit_until(row[0]))
                    apply_row(row)
            for row in rows:
                if row[0] < last_row_t - 1e-6:
                    dropped += 1
                    continue
                out.extend(emit_until(row[0]))
                apply_row(row)
            return out

        try:
            for resp in self._stub.ProcessAudioStream(
                    self._requests(pcm, settings.sample_rate),
                    timeout=self.timeout_s):
                part = resp.WhichOneof("stream_part")
                if part == "animation_data_stream_header":
                    names = list(
                        resp.animation_data_stream_header
                        .skel_animation_header.blend_shapes)
                    idx = [self._index.get((n or "").lower(), -1)
                           for n in (names or ARKIT_SHAPES)]
                elif part == "animation_data":
                    rows = [(float(w.time_code), list(w.values))
                            for w in resp.animation_data.skel_animation
                            .blend_shape_weights]
                    if not rows:
                        continue
                    rows.sort(key=lambda r: r[0])
                    batch = feed(rows)
                    if batch:
                        yield batch
        except Exception as exc:
            raise FaceSourceUnavailable(f"NIM stream failed: {exc}") from exc

        if idx is None and buffered:
            # Header never arrived (never observed): positional fallback,
            # matching the old whole-batch path's (names or ARKIT_SHAPES).
            idx = [self._index.get(n.lower(), -1) for n in ARKIT_SHAPES]
        tail = feed([])
        if applied == 0:
            raise FaceSourceUnavailable("NIM returned no animation data")
        # Hold the last pose through the sentence end (+1 frame), matching
        # the whole-batch path's duration.
        dur = max(last_row_t, audio.duration_ms / 1000.0) + 1.0 / fps
        total = int(round(dur * fps))
        while next_i < total:
            tail.append(FaceFrame(t_ms=next_i * 1000.0 / fps,
                                  weights=list(cur)))
            next_i += 1
        if dropped:
            log.warning("NIM: dropped %d late (out-of-order) rows", dropped)
        log.info("NIM: %d blendshape rows -> %d frames @%.0ffps (streamed)",
                 applied, next_i, fps)
        if tail:
            yield tail

    def generate(self, text: str, audio: SentenceAudio) -> list[FaceFrame]:
        """Whole-sentence batch (dump tooling / A/B): collect the stream."""
        frames: list[FaceFrame] = []
        for batch in self.generate_stream(text, audio):
            frames.extend(batch)
        return frames


def _wav_pcm(wav: bytes) -> bytes:
    """Strip RIFF header, return raw 16-bit PCM payload."""
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        raise FaceSourceUnavailable("NIM source expected RIFF/WAVE bytes")
    i = 12
    while i + 8 <= len(wav):
        cid = wav[i:i + 4]
        size = int.from_bytes(wav[i + 4:i + 8], "little")
        if cid == b"data":
            return wav[i + 8:i + 8 + size]
        i += 8 + size + (size & 1)
    raise FaceSourceUnavailable("no data chunk in wav")
