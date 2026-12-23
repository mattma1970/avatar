# Audio2Face-3D Bridge

The FastAPI backend talks to NVIDIA **Audio2Face-3D** through a small compiled
bridge binary, not through Python. This keeps the CUDA/C++ dependency out of the
web server and gives you crash isolation.

## Contract

```
a2f_bridge --wav <path.wav> --shapes arkit52 --jsonl
```

- Input: a 16-bit PCM mono WAV file (the synthesized sentence).
- Output: one JSON object per line on stdout, weights in the canonical
  `ARKIT_SHAPES` order (see `backend/app/arkit.py`):

```json
{"t_ms": 0.0, "w": [0.0, 0.13, 0.0, ... 52 floats ...]}
```

Timestamps are milliseconds from the start of the sentence audio. The backend
offsets them to utterance time and streams them to the browser.

## Building the bridge (outline)

1. Obtain the **Audio2Face-3D SDK** from NVIDIA (developer.nvidia.com / the
   open-sourced release). Models are gated on Hugging Face (license click-through).
2. The SDK's sample executables already do audio -> blendshape inference. The
   bridge is a thin `main()` that:
   - loads the WAV with the SDK's audio loader,
   - runs the A2F executor over it (v2.3: per-identity models Mark/Claire/James;
     v3.0: multi-identity diffusion, ~30 frames per 1s chunk),
   - runs the SDK's **blendshape decomposition** step to get the 52 ARKit
     coefficients (this is what maps the mesh/PCA output onto ARKit names),
   - prints one JSONL line per output frame.
3. Drop the compiled binary anywhere and set `A2F_BRIDGE_PATH=/abs/path/a2f_bridge`.

## Alternative: NVIDIA NIM (no C++ required)

NVIDIA also ships Audio2Face as a containerized **NIM** with a streaming
HTTP/gRPC API. If you'd rather not compile C++, implement the same
`FaceSignalSource` protocol (`backend/app/facesource/base.py`) against the NIM
endpoint: feed PCM chunks, collect `{t_ms, weights}`. No other code changes —
that is the point of the seam. (Check NIM's licensing terms against your plans.)

## Fallback

If `A2F_BRIDGE_PATH` is unset or the binary fails, the factory automatically
falls back to the rule-based source (`FALLBACK_ON_ERROR=1` by default), so the
spike always runs.
