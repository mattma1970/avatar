# HANDOFF NOTES - next agent (opencode + third-party coding model)
Date: 2026-12-23. Supersedes earlier drafts of this file.

## Mission
Improve the avatar's lip-sync quality. Established by audit: the head model
(arkit52.glb, 52 morphs) is GOOD - all morphs wired, correctly placed, full-weight
jawOpen moves verts ~13% of head height. The weakness is the CPU-side driver: a
hand-written phoneme->ARKit table with small amplitudes (vowel jawOpen <=0.55)
plus 90ms smoothing = subtle mouths. Fix path = drive the same morphs with
NVIDIA Audio2Face-3D NIM on the GPU (Option A, containerized). That client code
is COMPLETE but has NEVER BEEN RUN.

## GPU policy (changed 2026-12-23)
The 24GB GPU is DEDICATED to Audio2Face-3D NIM. The local coding model no longer
runs on this box at all (coding happens via third-party API). Consequences:
- scripts/gpu-to-a2f.sh, gpu-to-agent.sh, gpu-status.sh are DEPRECATED (kept for
  reference only). There is no model-swap dance anymore.
- To run NIM: just start it. No unload step.

## Current state
- backend/app/facesource/__init__.py factory order: A2FNimSource (if A2F_NIM_URL)
  -> A2FBridgeSource (if A2F_BRIDGE_PATH; Option B, binary never built) ->
  PhonemeFaceSource (default fallback, keep it alive, do not delete).
- backend/app/facesource/a2f_nim.py: full streaming gRPC client. Request:
  AudioStreamHeader{PCM,mono,sr,16-bit} -> 100ms AudioWithEmotion chunks ->
  EndOfAudio on A2FControllerService.ProcessAudioStream. Response: one-time
  blendshape-names header + FloatArrayWithTimeCode weights, resampled to
  FACE_FPS into dense 52-vectors. Failures raise FaceSourceUnavailable.
- Deps: requirements.txt has grpcio + ./proto/wheels/nvidia_ace-1.2.0-*.whl
  (compiled protos, upstream Apache-2.0). Dockerfile COPYs proto/wheels/.
- NIM deployment: ~/a2f-samples/quick-start docker compose, tag
  nvcr.io/nim/nvidia/audio2face-3d:1.3 (35.9 GB), TWO services: one-shot TRT
  model-gen then serving. Needs NGC_API_KEY exported by the user.
- SWITCHOVER COMPLETE (2026-12-23, this session) - the NIM client code ran
  for the first time and WORKED with no schema drift (wheel 1.2.0 vs image
  1.3 was fine for ProcessAudioStream).
  - Serving endpoint: host network, bidirectional gRPC on 0.0.0.0:52000
    (configs/deployment_config.yaml). Serving container name:
    quick-start-a2f-3d-service-1.
  - Backend container (bridge network) reaches it via
    grpc://host.docker.internal:52000 (extra_hosts host-gateway mapping in
    docker-compose.yml). Repo .env now pins FACE_SOURCE=a2f +
    A2F_NIM_URL durably (any bare `docker compose up -d` keeps them).
  - GOTCHA fixed: quick-start/a2f-3d-init-data bind dir must be
    world-writable (chmod 777) - the NIM image runs as uid 1000 (nvs) and
    TRT engine saving fails silently otherwise (init exits 1).
  - GOTCHA learned: the 35.9GB image pull shows long silent phases (disk
    extraction/checksum), which look like stalls. Disk IO (/proc/diskstats
    deltas) is the reliable liveness signal, not RX counters or log lines.
- QUALITY DEBUG TOOLING BUILT + verified: per-utterance dumps
  (backend/app/facedump.py, FACE_DUMP_DIR=/dumps -> repo ./dumps/),
  offline capture (backend/scripts/dump_utterance.py, --reuse replays a
  dump's exact audio through another source for apples-to-apples A/B),
  offline report (backend/scripts/face_report.py), frontend HUD
  (frontend/src/debug/hud.ts, topbar checkbox; playhead + top-5 weights).
  Both docker images rebuilt with all of it.
- A/B RESULT (same sentence, same Kokoro audio, first NIM run):
  phoneme baseline dumps/20261223T074947_phoneme-baseline-19c73f.json
  vs NIM dumps/20261223T105742_nim-5009f2.json:
    shapes active 8 -> 35 (of 52)
    jawOpen peak 0.43 -> 0.56;  motion 0.68 -> 1.22 /s
    jawOpen corr(audio env) +0.27 -> +0.43
    mouth energy 2.16 -> 4.99 /s
  I.e. the NIM more than doubles mouth motion, uses 4x more of the face,
  and tracks the audio envelope better - quantified confirmation of the
  audit's diagnosis (phoneme table amplitudes too small).
- SUBJECTIVE JUDGMENT (2026-12-23 evening, user verdict): NIM CLEARS THE
  BAR. "Really impressive"; the only visible flaw was first-utterance
  desync (audio started ~0.3-1.1 s before the mouth moved, then snapped
  into sync) - diagnosed and fixed the same evening (next bullet).
- LEVEL 1 STREAMING SHIPPED (2026-12-23 evening): face frames now relay to
  the client INCREMENTALLY while the NIM processes (it runs ~8x real time),
  instead of one whole-sentence batch after EndOfAudio.
  - Root cause of the desync: orchestrator sent audio, then awaited the
    full NIM batch; client decays to neutral while faceBuffer is empty
    (App.tsx render loop), then snaps to the audio-clock position when the
    batch lands. Window = NIM round trip + 0.15 s player lead; scales with
    sentence length (worst on the long standard sentence = first test of a
    sitting). NOT NIM cold-start: 0.5 s batch latency even after 11 h idle
    (TRT engines stay resident, 5.5 GB VRAM); not the frames themselves
    (mouth moves 60-200 ms BEFORE speech onset in every dump).
  - Changes: a2f_nim.py generate_stream() - incremental causal resampler
    (identical semantics to the old batch loop incl. the 1e-6 row/frame
    tolerance); generate() is now a collector over it. orchestrator.py
    _face_frames() - producer thread -> asyncio.Queue -> each batch relayed
    as its own face message; non-streaming sources keep the single-batch
    path; FaceSourceUnavailable still degrades to audio-only. Frontend
    UNCHANGED: it already samples partial buffers (sampleFrames) and holds
    the last pose when the playhead runs past the arrived wavefront.
  - Verified: (1) regression - dump_utterance --reuse on the baseline audio
    through the new code is BYTE-IDENTICAL to the batch-mode recheck dump
    (126/126 frames, 0 mismatches); (2) live - new scripts/ws_stream_probe.py
    (times every WS message): first face batch 34 ms after the sentence
    message (player lead is 150 ms, so frames arrive before audio is
    audible), 125 batches for the 4.15 s sentence, NIM pass done ~0.5 s in;
    (3) A/B report unchanged vs the batch-mode run. Backend image rebuilt;
    both changes are backend-only.
  - Note: TTFA unchanged (audio still goes first, whole-sentence WAV).
    ~125 tiny face messages per sentence is fine on localhost; coalescing
    (flush every ~100 ms) is a micro-optimization if ever needed.
- Live stack: docker compose ps shows backend (face source
  audio2face-3d-nim) + frontend (HUD build). UI at http://localhost:8080.
  Default character is now the ARKit GLB head (/characters/arkit52.glb,
  2026-12-23 evening) instead of the procedural placeholder - matches the
  test protocol (judge the NIM on the real 52-morph head).

## Open items (priority order)
1. DONE this session: image pull, NIM up (init chmod fix), port resolved
   (host 52000), backend on NIM source, debug tooling, baseline + NIM dumps,
   A/B delta reported.
2. DONE (2026-12-23 evening): subjective judgment - NIM clears the bar; the
   one visible flaw (first-utterance audio-leads-face) was root-caused and
   fixed by Level 1 streaming (see Current state).
3. Try the other stylization models (mark/james) the same way -
   A2F_3D_MODEL_NAME=<m> docker compose up -d in ~/a2f-samples/quick-start,
   then re-run dump_utterance --reuse + report (same standard sentence).
4. Wheel is 1.2.0 vs image 1.3: no drift seen on ProcessAudioStream; if any
   other call errors on schema, recompile vendored protos with upstream
   proto/generate_code_from_protos.py inside the backend container.
5. Fallback-path plan (only if NIM loses): phoneme table retune
   (amplitudes/timing) - the phoneme source stays alive as the control group.
6. Level 2 true streaming (chunked TTS audio interleaved with paced NIM
   feeding) + mid-sentence cancel + agent loop in orchestrator.py - design
   recorded in the Roadmap section below.

## Roadmap: Level 2 — true end-to-end streaming (design recorded 2026-12-23)

Level 1 (shipped, see Current state) streams the FACE side only: audio is
still one WAV per sentence, and TTS still synthesizes the whole sentence
before anything is sent. Level 2 interleaves everything as it is produced.
Motivation: TTFA drops from full-sentence TTS (~1 s for the standard
sentence; measured 0.67 s via ws_stream_probe) to first-chunk latency
(~0.2-0.3 s), the NIM processes while Kokoro is still speaking (pipeline
latency hides entirely), and mid-sentence cancel becomes meaningful.

Design pieces — the building blocks all exist, none are wired together:

1. TTS chunking: kokoro_tts.py already iterates KPipeline, which yields
   audio chunk-by-chunk WITH per-word timestamps (misaki join_timestamps);
   the code currently flattens the chunks into one WAV (kokoro_tts.py:46-67).
   Need: a chunked synthesize API — generator of (pcm_chunk, word_spans,
   final_flag) — plus partial SentenceAudio bookkeeping. Mind the word
   timestamp offset arithmetic (misaki timestamps are chunk-relative; the
   flattening code already shows the offset accumulation).
2. Wire protocol: either reuse `sentence` messages as chunks (add a `final`
   flag; duration_ms becomes per-chunk) or add an `audio_chunk` type. The
   player chains slots seamlessly already (enqueueOne schedules each buffer
   after the previous ends), so chunked audio needs NO client redesign.
   Keep face frames utterance-absolute (offset_ms) exactly as now.
3. NIM feeding: pace the AudioWithEmotion chunks as TTS produces them
   (~real time) instead of dumping the whole PCM at full gRPC speed.
   RISK to validate: the NIM has only been exercised at full-speed feeding;
   confirm output rows still track input time under real-time pacing, and
   that the ~8x processing headroom keeps the frame wavefront ahead of the
   playhead (it should — the margin is large). If the NIM needs a fuller
   window to emit rows, a small TTS-side lead (buffer the first ~2 chunks
   before starting playback) restores slack.
4. Cancel: barge-in -> stop TTS iteration between chunks, cancel the gRPC
   stream (drop the response iterator; the RPC cancels server-side), reset
   player + faceBuffer (the client already resets both on `begin`).
5. Dump tooling: dump_utterance --reuse replays a dump's sentence audio;
   chunked sessions should still record a JOINED WAV per sentence (current
   dump shape) so face_report.py and the A/B ground rules keep working
   unchanged.

Non-goals: emotion payloads (AudioWithEmotion carries emotions; we send
none), streaming for the phoneme/rule sources (they stay batch; only the
NIM path benefits), and browser-side rendering changes (hold-last-pose
already handles sparse frame arrival).

## Ground rules
- Same test sentence for every A/B comparison; keep the first recording as baseline.
- Never commit NGC keys or paste them into logs.
- FACE_SOURCE=a2f with fallback disabled must fail LOUDLY; preserve that behavior.
- Repo: /home/mattma/repos/avatar. Companion docs: scripts/SWITCHOVER.md (runbook),
  backend/proto/NOTES.md (schema details + session history).

## Your first moves
1. Read this file, scripts/SWITCHOVER.md (runbook), backend/proto/NOTES.md.
2. Verify the stack: `docker compose ps` + `curl localhost:8000/health` ->
   face_source should be audio2face-3d-nim (repo .env pins it); if the NIM
   containers are down: `cd ~/a2f-samples/quick-start && NGC_API_KEY exported
   && A2F_3D_MODEL_NAME=claire docker compose up -d` (init needs the chmod
   777 on a2f-3d-init-data, already applied).
3. Judge quality in the browser (http://localhost:8080, HUD on) with the
   standard sentence; dumps land in ./dumps automatically - use
   scripts/face_report.py on any pair for numbers.
4. Decide: NIM clears the bar (-> try mark/james stylizations) or not
   (-> phoneme retune plan).
