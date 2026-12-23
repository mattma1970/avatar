#!/usr/bin/env bash
# One-line GPU ownership view: who holds VRAM right now.
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' | grep -i a2f || true
