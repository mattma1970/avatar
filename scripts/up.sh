#!/usr/bin/env bash
# Start EVERYTHING the avatar needs: the compose stack (backend, frontend,
# llm, decision-model, ollama, qdrant) plus the external Audio2Face-3D NIM
# (NVIDIA's quick-start stack — host-network gRPC on the port in
# A2F_NIM_URL; the NIM is deliberately NOT part of this repo's compose, see
# README "Fresh-install notes").
#
# Idempotent: safe to re-run when everything is already up.
#
# Usage: scripts/up.sh
# Env:
#   A2F_QUICKSTART_DIR  A2F NIM quick-start project
#                       (default ~/a2f-samples/quick-start)
#   NGC_API_KEY         required by the NIM stack (compose secret)
#
# Exit codes: 0 = avatar core up (NIM may be degraded — loudly warned);
#             1 = avatar core failed to come up.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NIM_DIR="${A2F_QUICKSTART_DIR:-$HOME/a2f-samples/quick-start}"
tag()  { echo "[up] $*"; }
warn() { echo "[up] WARNING: $*" >&2; }

# --- 0. GPU pre-flight (diagnostics only) -----------------------------------
# llm + decision-model (and the A2F NIM) all need GPU VRAM; a busy studio
# session is the usual suspect when they fail to come up.
if command -v nvidia-smi >/dev/null 2>&1; then
  tag "GPU: $(nvidia-smi --query-gpu=memory.used,memory.total \
              --format=csv,noheader | head -1)"
fi

# --- 1. avatar compose stack -------------------------------------------------
tag "avatar stack: docker compose up -d --wait"
if ! (cd "$ROOT" && docker compose up -d --wait); then
  warn "avatar services did not reach healthy/running:"
  (cd "$ROOT" && docker compose ps -a \
      --format 'table {{.Service}}\t{{.Status}}') || true
  echo "[up] hints: docker compose logs <service> — llm/decision-model need" \
       "GPU VRAM (a busy studio session can block them; see scripts/gpu-status.sh)" >&2
  exit 1
fi
tag "avatar stack: all services healthy/running"

# --- 2. A2F NIM quick-start (external stack, host network) -------------------
NIM_URL="$(grep -E '^A2F_NIM_URL=' "$ROOT/.env" 2>/dev/null | tail -1 \
           | cut -d= -f2- | tr -d '[:space:]')"
NIM_PORT="${NIM_URL##*:}"
nim="ok"   # ok | skipped | degraded

# The quick-start compose is actor-parameterized: A2F_3D_MODEL_NAME selects
# the stylization model whose TRT engines the one-shot init generates
# (claire|mark|james — configs/ holds one *_stylization_config.yaml each;
# leaving it unset makes compose default it to a BLANK string and the init
# fails). Default here: reuse the model whose engines already exist in the
# init volume (a2f-3d-init-data/*_v*.trt) — restarts then don't regenerate
# engines and the served model matches what the face-dump baselines were
# built with. Fall back to the backend's default actor (claire) when no
# engines are on disk.
NIM_MODEL="${A2F_3D_MODEL_NAME:-}"
if [[ -z "$NIM_MODEL" && -d "$NIM_DIR/a2f-3d-init-data" ]]; then
  NIM_MODEL="$(ls "$NIM_DIR/a2f-3d-init-data" 2>/dev/null \
               | grep -E '_v[0-9]' | head -1 | sed 's/_v[0-9].*//')"
  [[ -n "$NIM_MODEL" ]] && tag "A2F NIM model: $NIM_MODEL (reusing existing TRT engines)"
fi
if [[ -z "$NIM_MODEL" ]]; then
  NIM_MODEL="claire"
  tag "A2F NIM model: claire (default — no engines on disk yet, first init will generate them)"
fi

if [[ -z "$NIM_URL" ]]; then
  tag "A2F_NIM_URL not configured — face source uses its FACE_SOURCE fallback"
  nim="skipped"
elif [[ ! -d "$NIM_DIR" ]]; then
  warn "A2F quick-start not found at $NIM_DIR — the face degrades to audio-only."
  nim="degraded"
elif [[ -z "${NGC_API_KEY:-}" ]]; then
  warn "NGC_API_KEY is not set — cannot start the A2F NIM; the face degrades to audio-only."
  nim="degraded"
else
  if (cd "$NIM_DIR" && docker compose ps --status running --services 2>/dev/null \
        | grep -qx 'a2f-3d-service'); then
    # Already running: skip `up` — compose would otherwise re-execute the
    # one-shot a2f-3d-init container on every invocation (fast when the TRT
    # engines exist, but pointless churn). The port probe below still
    # verifies readiness. To serve a DIFFERENT model, stop the stack first
    # (A2F_3D_MODEL_NAME=... docker compose up then recreates it).
    tag "A2F NIM: already running (skipping up)"
  else
    tag "A2F NIM: docker compose up -d --wait ($NIM_DIR, model=$NIM_MODEL)"
    if (cd "$NIM_DIR" && A2F_3D_MODEL_NAME="$NIM_MODEL" \
         NGC_API_KEY="$NGC_API_KEY" docker compose up -d --wait); then
      tag "A2F NIM: service up"
    else
      warn "A2F NIM failed to start — see: (cd $NIM_DIR && docker compose logs a2f-3d-init a2f-3d-service)"
      warn "the face degrades to audio-only for this session."
      nim="degraded"
    fi
  fi
fi

# --- 3. readiness checks -----------------------------------------------------
tag "backend /health: $(curl -sf http://localhost:8000/health | head -c 200)"

# The NIM's TRT engines keep loading for a moment after the container is
# 'running', so probe the port with bounded retries instead of assuming.
if [[ "$nim" == "ok" && "$NIM_PORT" =~ ^[0-9]+$ ]]; then
  reachable=0
  for _ in $(seq 1 30); do
    if (exec 3<>"/dev/tcp/127.0.0.1/$NIM_PORT") 2>/dev/null; then
      reachable=1
      break
    fi
    sleep 2
  done
  if (( reachable )); then
    tag "A2F NIM: reachable on 127.0.0.1:$NIM_PORT (from A2F_NIM_URL)"
  else
    warn "A2F NIM not reachable on :$NIM_PORT after 60s (engines still loading?) — the first utterance may fall back to audio-only."
    nim="degraded"
  fi
fi

BOOKS="$(curl -sf http://localhost:8000/books | grep -o '"slug"' | wc -l || true)"
if (( ${BOOKS:-0} > 0 )); then
  tag "ingested books: $BOOKS (GET /books)"
else
  warn "no books ingested yet — book_search has nothing to retrieve (README: Book RAG ingest)."
fi

# --- 4. summary ---------------------------------------------------------------
case "$nim" in
  ok)       FACE="A2F NIM up (:$NIM_PORT)" ;;
  skipped)  FACE="NIM not configured (FACE_SOURCE fallback)" ;;
  degraded) FACE="DEGRADED — audio-only (face off)" ;;
esac
if [[ "$nim" != "ok" ]]; then
  warn "face pipeline: $FACE — to fix: cd $NIM_DIR && docker compose up -d (needs NGC_API_KEY)"
fi
tag "summary: avatar stack up · face: $FACE · books: ${BOOKS:-0}"
tag "UI: http://localhost:8080 · API: http://localhost:8000/health"
exit 0
