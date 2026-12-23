# Audio2Face-3D NIM switchover runbook (Option A) — updated 2026-12-23

Assumptions: NGC key exported as $NGC_API_KEY in the shell you run these from;
repo at ~/repos/avatar; samples repo cloned at ~/a2f-samples.

GPU policy (2026-12-23): the 24GB GPU is DEDICATED to Audio2Face-3D NIM; the
local coding model no longer runs on this box. There is NO model-swap dance:
ignore gpu-to-a2f.sh / gpu-to-agent.sh / gpu-status.sh (deprecated). If a
stale llama-server still holds VRAM, stop it by hand before step 1.

## 0. Prep (any time, no GPU needed)
```bash
git clone --depth 1 https://github.com/NVIDIA/Audio2Face-3D-Samples ~/a2f-samples
cd ~/repos/avatar && docker compose build backend   # grpcio + nvidia_ace wheel + dump tooling
```

## 1. Start NIM (first `up` pulls ~10 GB; first run also does a minutes-long
one-shot TensorRT model-gen, then starts serving)
```bash
cd ~/a2f-samples/quick-start
A2F_3D_MODEL_NAME=claire docker compose up -d
docker compose logs -f a2f-3d-init     # TRT gen; wait for it to complete
docker compose ps                       # a2f-3d-service should be Up
```

## 2. Serving endpoint (RESOLVED — no port hunting needed)
- The serving container uses `network_mode: host`, so it listens directly on
  the host: bidirectional gRPC on **0.0.0.0:52000** (see
  configs/deployment_config.yaml, secure_mode disabled).
- No compose port-publish override is needed. Verify with:
  `ss -tlnp | grep 52000` or `docker exec a2f-3d-service ss -tlnp`.

## 3. Point the backend at NIM and restart it
The backend container runs on a bridge network, so `localhost` will NOT
reach the host-networked NIM: docker-compose.yml already maps
`host.docker.internal` to the host gateway for the backend service.
```bash
cd ~/repos/avatar
FACE_SOURCE=a2f A2F_NIM_URL=grpc://host.docker.internal:52000 \
  docker compose up -d backend
docker compose logs backend | grep "face source"
```
- `face source: audio2face-3d-nim`  -> live.
- `A2F NIM unavailable (...); falling back` -> read the reason in the log
  (deps / schema / connection) and fix before judging quality.

## 4. A/B comparison (same sentence, first recording = baseline)
```bash
# baseline (phoneme source, already recorded if dumps/ has phoneme-baseline-*):
docker run --rm -e HF_HOME=/models/hf -v avatar_models:/models \
  -v $PWD/dumps:/dumps avatar-backend \
  python scripts/dump_utterance.py --label phoneme-baseline --source phoneme
# NIM run over the SAME audio (no re-synthesis -> apples-to-apples):
# NOTE: --reuse takes the IN-CONTAINER path (/dumps/...), not the host path,
# and plain `docker run` on Linux needs --add-host for host.docker.internal.
docker run --rm --add-host=host.docker.internal:host-gateway \
  -e A2F_NIM_URL=grpc://host.docker.internal:52000 \
  -v $PWD/dumps:/dumps avatar-backend \
  python scripts/dump_utterance.py --label nim --source nim \
  --reuse /dumps/<phoneme-baseline>.json
# report the delta:
docker run --rm -v $PWD/dumps:/dumps avatar-backend \
  python scripts/face_report.py /dumps/<baseline>.json /dumps/<nim>.json
```
The live HUD (topbar checkbox) shows playhead + top-5 weights while judging
in the browser. Per-utterance dumps are also written automatically from live
sessions (FACE_DUMP_DIR=/dumps, bind-mounted to ./dumps).

## 4b. Verify incremental face streaming (Level 1)
The face batch is relayed per NIM row; first frames should reach the client
within tens of ms of the sentence message (audio lead is 150 ms, so frames
must arrive before the mouth needs them):
```bash
docker run --rm --network host avatar-backend python scripts/ws_stream_probe.py
```
Expect: `first_face_ms` ~tens of ms, `batches` >> 1 per sentence,
RESULT: streaming OK.

## 5. Roll back to the phoneme source
```bash
docker compose up -d backend   # without env vars -> FACE_SOURCE=auto -> phoneme
```

## Known open items (see backend/proto/NOTES.md)
- Wheel is 1.2.0 vs image 1.3 - if the stream errors on schema, recompile
  protos from backend/proto inside the backend container with upstream
  proto/generate_code_from_protos.py.
- TRT model-gen on first run needs a few minutes of GPU; cached afterwards.
