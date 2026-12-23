# Backend image. NOTE: the spike (stub TTS + rule-based face source) is
# CPU-only, so this plain image works anywhere. For Kokoro-GPU or the A2F
# bridge you need a CUDA base image + `docker run --gpus all` (or the
# `deploy.resources.reservations.devices` block in docker-compose.yml).
FROM python:3.11-slim

# System libs: espeak-ng (phonemization for Kokoro/misaki), libsndfile1 (soundfile)
RUN apt-get update \
    && apt-get install -y --no-install-recommends espeak-ng libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch: the server GPU is reserved for other workloads, and
# Kokoro-82M runs comfortably on CPU. When you want GPU, delete this line and
# rebuild — the default PyPI torch on Linux is the CUDA build.
#
# Pinned to 2.7.1: kokoro 0.9.4 needs torch.jit.script, which newer torch
# releases have removed ("module 'torch.jit' has no attribute 'script'").
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
# compiled Audio2Face-3D NIM protos wheel (referenced by requirements.txt)
COPY proto/wheels/ proto/wheels/
RUN pip install --no-cache-dir -r requirements.txt

# Pre-fetch the spaCy model misaki[en] downloads lazily on first use, so the
# first TTS request doesn't stall (and the image works offline afterwards).
RUN python -m spacy download en_core_web_sm

COPY app/ app/
COPY scripts/ scripts/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
