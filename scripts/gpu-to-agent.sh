#!/usr/bin/env bash
# Stop the Audio2Face service and reload the local coding-agent model onto the GPU.
# Usage: scripts/gpu-to-agent.sh
set -euo pipefail

LLAMA_PORT=47813
KEY_FILE="/home/mattma/.unsloth/studio/auth/llama_api_key_202f50205a336ffa"
VRAM_AGENT_ABOVE_MIB=10000

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# 1. Stop + remove the A2F container (no-op if absent).
if docker ps -a --format '{{.Names}}' | grep -qx a2f3d; then
  echo "[gpu-to-agent] stopping a2f3d container"
  docker rm -f a2f3d
fi
sleep 3

echo "[gpu-to-agent] GPU free check: $(vram_used) MiB used"

# 2. Reload the coding-agent model into VRAM.
KEY="$(cat "$KEY_FILE" 2>/dev/null || true)"
if [[ -n "$KEY" ]]; then
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 300 -X POST \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d '{}' "http://127.0.0.1:$LLAMA_PORT/models/load" || true)
  echo "[gpu-to-agent] POST /models/load -> HTTP ${code:-000}"
fi

# 3. Wait until the model is resident again.
t=0
while (( t < 600 )); do
  if (( $(vram_used) > $VRAM_AGENT_ABOVE_MIB )); then
    echo "[gpu-to-agent] coding agent back on GPU: $(vram_used) MiB used"
    exit 0
  fi
  sleep 5; t=$((t+5))
  echo "[gpu-to-agent] waiting for model reload... $(vram_used) MiB used (${t}s)"
done
echo "[gpu-to-agent] WARN: model not resident after 600s; check llama-server logs"
exit 1
