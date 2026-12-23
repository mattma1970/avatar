#!/usr/bin/env bash
# Free the GPU from the local coding agent and start the Audio2Face service.
# Usage: scripts/gpu-to-a2f.sh
set -euo pipefail

LLAMA_PORT=47813
KEY_FILE="/home/mattma/.unsloth/studio/auth/llama_api_key_202f50205a336ffa"
CONF="$(dirname "$0")/a2f-service.conf"
VRAM_FREE_BELOW_MIB=2000

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
wait_vram() {  # wait_vram <threshold_mib> <timeout_s>
  local thr=$1 t=0
  while (( t < $2 )); do
    (( $(vram_used) < thr )) && return 0
    sleep 2; t=$((t+2))
  done
  return 1
}

echo "[gpu-to-a2f] before: $(vram_used) MiB used"

# 1. Gracefully unload the coding-agent model (keeps llama-server process alive).
KEY="$(cat "$KEY_FILE" 2>/dev/null || true)"
if [[ -n "$KEY" ]]; then
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 10 -X POST \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{}' "http://127.0.0.1:$LLAMA_PORT/models/unload" || true)
  echo "[gpu-to-a2f] POST /models/unload -> HTTP ${code:-000}"
fi

# 2. If VRAM is still held, fall back to stopping the process (studio may respawn it).
if ! wait_vram $VRAM_FREE_BELOW_MIB 60; then
  echo "[gpu-to-a2f] unload did not free VRAM; stopping llama-server"
  pkill -f 'llama-server -m' || true
  wait_vram $VRAM_FREE_BELOW_MIB 60 || { echo "[gpu-to-a2f] ERROR: VRAM still held"; exit 1; }
fi
echo "[gpu-to-a2f] GPU free: $(vram_used) MiB used"

# 3. Start the Audio2Face service from config (NIM container or bridge binary).
if [[ ! -f "$CONF" ]]; then
  echo "[gpu-to-a2f] ERROR: $CONF missing. Copy a2f-service.conf.example to a2f-service.conf first."
  echo "[gpu-to-a2f] GPU is now free but no A2F service was started."
  exit 1
fi
# shellcheck disable=SC1090
source "$CONF"
if [[ -z "${A2F_LAUNCH_CMD:-}" ]]; then
  echo "[gpu-to-a2f] ERROR: A2F_LAUNCH_CMD empty in $CONF"; exit 1
fi
echo "[gpu-to-a2f] launching: $A2F_LAUNCH_CMD"
bash -c "$A2F_LAUNCH_CMD"

echo "[gpu-to-a2f] after: $(vram_used) MiB used"
echo "[gpu-to-a2f] done. To flip the backend: FACE_SOURCE=a2f (plus A2F_BRIDGE_PATH if using the bridge binary), then: docker compose up -d backend"
