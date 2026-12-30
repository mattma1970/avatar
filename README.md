# Avatar Spike — Talking Head with Pluggable Face Animation

A real-time talking avatar: **FastAPI backend** (GPU server) +
**React/TypeScript frontend** (browser, Three.js). This began (2026-12) as
a spike answering one question — *does Audio2Face-3D-driven lip-sync look
natural enough?* — and grew into the foundation of the product in
**VISION.md**: an embodied customer-service agent. The technical contract
is **SPEC.md**; the session narrative is **HANDOFF.md**.

## Architecture

```
TTS audio ──► FaceSignalSource (pluggable)
              ├─ rule-based        (phoneme→ARKit heuristic; zero deps; control group)
              ├─ audio2face-3d    (NVIDIA SDK bridge; the quality path)
              └─ (future: Azure visemes, …)
                      │
                      ▼   NEUTRAL PROTOCOL: ARKit-52 weight frames + t_ms
                 WebSocket (JSON; base64 WAV audio chunks)
                      │
                      ▼
              AvatarRenderer (pluggable)
              ├─ ARKitGLBAvatar        (photoreal GLB + morph targets)
              └─ ProceduralTestAvatar (zero-asset placeholder)
```

Two seams, both cheap:
- **Face source** swaps without touching TTS or the client.
- **Character** swaps without touching the protocol or the server.

The protocol speaks only canonical **ARKit 52 blendshape weights** (Apple's
`ARFaceAnchor.BlendShapeLocation` set). All character- and source-specific
knowledge lives behind the interfaces.

## Quickstart (local, no GPU needed)

Backend:
```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
# or: python scripts/smoke_test.py   (no server; validates the pipeline)
```

Frontend:
```bash
cd frontend
npm install
npm run dev        # http://localhost:5173, proxies /ws to :8000
```

Type a message, hit Send. With default settings you get stub "voice" tones +
rule-based mouth movement — enough to validate the full pipeline, measure TTFA,
and exercise the protocol.

## Docker

```bash
docker compose up --build
# frontend: http://localhost:8080   backend: http://localhost:8000/health
```

**Full stack including the face NIM** (one command — also starts NVIDIA's
external Audio2Face-3D quick-start stack and verifies everything):
```bash
scripts/up.sh
```

**Fresh-install notes (one command pulls/starts everything except the NIM):**
- `docker compose up` automatically PULLS the `llm` image
  (`ghcr.io/ggml-org/llama.cpp:server-cuda`) — there is no Dockerfile for
  it because it's a prebuilt upstream image, not something we build.
- First boot downloads models quietly: the LLM brain (~5 GB LFM2 GGUF,
  several minutes — `docker logs -f avatar-llm-1` to watch) and Kokoro
  (~330 MB on the first utterance). Both are cached in volumes.
- The Audio2Face-3D NIM is NOT in this compose (it's NVIDIA's own
  quick-start stack, ~36 GB + NGC_API_KEY + one-shot TRT engine gen).
  Without it the app still runs: chat/voice/LLM work and the face source
  falls back to the phoneme control group. To add it, follow
  `scripts/SWITCHOVER.md`, then `.env` already pins the NIM settings —
  or just run `scripts/up.sh`, which starts this stack AND the NIM
  (needs `NGC_API_KEY` in the environment).
- Optional pre-fetch: `docker compose pull llm`.

Notes:
- The default spike path is **CPU-only** (Kokoro runs on CPU-only PyTorch);
  the commented `deploy` block in `docker-compose.yml` enables GPU passthrough
  for Kokoro/A2F when the GPU frees up.
- Real voice (Kokoro-82M) ships in the image and is the default engine
  (`TTS_ENGINE=auto`). The first request downloads ~330 MB of weights into
  the `models` volume (`HF_HOME=/models/hf`); rebuilds don't re-download.
- nginx proxies `/ws` with the WebSocket upgrade headers (`frontend/nginx.conf`).

## Configuration (`.env` — single source of truth)

Copy [`.env.example`](.env.example) to `.env` and edit there; `.env` is
gitignored. `docker-compose.yml` passes every setting below through to the
backend (and uses the model pins for the `llm` / `decision-model` services),
and the defaults shown match the compose/config fallbacks.

| Var | Default | Meaning |
|---|---|---|
| `TTS_ENGINE` | `auto` | `auto` / `stub` / `kokoro` |
| `TTS_VOICE` | `af_heart` | default Kokoro voice pack (UI can override per request) |
| `FACE_SOURCE` | `auto` | `auto` / `rule` / `a2f` |
| `A2F_BRIDGE_PATH` | *(empty)* | path to compiled A2F bridge binary |
| `A2F_NIM_URL` | *(empty)* | containerized A2F NIM gRPC endpoint (e.g. `grpc://host.docker.internal:52000`); takes precedence over the bridge path |
| `A2F_NIM_PROTO` | `proto/a2f3d.proto` | vendored A2F proto path |
| `A2F_STYLE` | *(empty)* | A2F motion-style preset sent per request: `claire` / `mark` / `james`, or a saved custom actor id (see below); empty = NIM serving-YAML defaults. The UI actor selector overrides per session |
| `A2F_FACE_PARAMS` | *(empty)* | comma-separated `key=value` face-param overrides merged onto the preset (e.g. `lowerFaceStrength=1.6`) |
| `A2F_CUSTOM_STYLES_DIR` | `/custom-styles` | dir for custom actors saved from the tuning panel (`POST /api/styles`); compose mounts `./custom-styles` → `/custom-styles` |
| `SAMPLE_RATE` | `24000` | TTS output sample rate |
| `FACE_FPS` | `30` | face frame emission rate |
| `FALLBACK_ON_ERROR` | `1` | fall back to rule-based if A2F fails |
| `FACE_DUMP_DIR` | `/dumps` | per-utterance face dumps dir (mounted to `./dumps`) |
| `LLM_BASE_URL` | `http://llm:8000/v1` (compose) | OpenAI-compatible endpoint for the avatar's brain (compose points it at the local `llm` service); empty disables chat |
| `LLM_API_KEY` | `sk-local` | bearer key sent to `LLM_BASE_URL` |
| `LLM_MODEL` | `local` | model name passed to the LLM endpoint |
| `LLM_HF_REPO` | `LiquidAI/LFM2-8B-A1B-GGUF:Q4_K_M` | llama.cpp `-hf` model spec (repo:quant) for the `llm` compose service — swap to any GGUF whose chat template honors `enable_thinking` to make `/thinking` take effect; the default LFM2-8B has no thinking mode, and always-thinking models (e.g. LFM2.5 thinking) ignore the switch |
| `LLM_SYSTEM_PROMPT` | *(empty → concise persona)* | system prompt; empty uses "You are a concise voice assistant." |
| `LLM_MAX_TOKENS` | `256` | output token budget for normal chat requests |
| `LLM_THINKING_MAX_TOKENS` | `1024` | output token budget when per-request thinking is on (must leave room for reasoning **and** the answer) |
| `LLM_TEMPERATURE` | `0.7` | sampling temperature for normal chat |
| `LLM_TOOL_TEMPERATURE` | `0` | sampling temperature on tool-aware requests |
| `LLM_HISTORY_MESSAGES` | `16` | conversation history kept per session (messages) |
| `INTENT_CLASSIFIER` | `decision_model` | `decision_model` (local d1 router at `DECISION_MODEL_URL`) or `regex` (deterministic pre-execution). Unknown values or `decision_model` with an empty URL log a warning and route turns with no tool — the main LLM answers directly (AVA-39; regex runs only when explicitly configured) |
| `DECISION_MODEL_URL` | `http://decision-model:8000` (compose) | llama.cpp `/v1/systemone` endpoint of the `decision-model` compose service (AVA-32): a Liquid d1 decision model picks which registered tool a chat turn needs, or none, and the chat prompt is prefixed with `Use the '<tool>' to answer the following question.`; follow-up tool turns are first rewritten into standalone tool queries from the conversation; empty = turns route with no tool (WARNING at build time). Any per-turn failure (unreachable/timeout/malformed/out-of-catalog choice) routes that turn to no tool (`source=decision_model_unavailable` in the trace; AVA-39) |
| `DECISION_MODEL_TIMEOUT_S` | `2` | per-turn timeout for the decision-model call before falling back to regex |
| `DECISION_MODEL_HF_REPO` | `LiquidAI/d1-3B-GGUF:Q8_0` | llama.cpp `-hf` model spec for the `decision-model` compose service (GPU, context bounded to 4096). `LiquidAI/d1-omni-600M-GGUF:Q8_0` is the smaller evaluated alternative — it answers the follow-up gate question with inverted polarity and needs the alternate wording documented in AVA-32 before swapping it in |
| `FIRECRAWL_API_KEY` | *(empty)* | Firecrawl search key; empty disables `web_search` |
| `FIRECRAWL_TIMEOUT_S` | `12` | Firecrawl request timeout |
| `RAG_QDRANT_URL` | `http://qdrant:6333` (compose) | Qdrant endpoint of the `qdrant` compose service (book RAG vector store) |
| `RAG_EMBED_URL` | `http://ollama:11434` (compose) | Ollama endpoint serving the embedding model; the `ollama` compose service is a self-contained CPU embedder — point at any other Ollama (e.g. a host instance) to reuse it |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model (768 dims, cosine) |
| `RAG_TOP_K` | `5` | chunks retrieved per book query |
| `RAG_DATA_DIR` | `/data` (compose → host `./data`) | per-book ingest artifacts (BM25 vocab) + the `books/manifest.json` catalog; Qdrant storage lives in `./data/qdrant_storage`. Gitignored — put source .docx files under `./data` so the backend container can ingest them |
| `LOG_LEVEL` | `INFO` | backend Python log level |
| `AGENT_TRACE` | `0` | `1` enables structured JSON trace lines (`app.agent.trace` logger) with full LLM messages, responses including any reasoning/thinking tokens, tool calls/results, and final output; written to backend logs and persisted to a timestamped JSONL file; off by default so routine logs never contain conversation bodies |
| `AGENT_TRACE_FILE` | `/logs/agent-trace-{timestamp}.jsonl` | Timestamped JSONL path template for trace events when `AGENT_TRACE=1`; `{timestamp}` expands at backend start to UTC `YYYYMMDD-HHMMSS` (e.g. `agent-trace-20261229-233200.jsonl`), with a `-1` suffix on same-second collisions; compose mounts host `./logs` at `/logs` |

## Book RAG (ingested books)

Books are `.docx` files ingested into the `qdrant` compose service — one
collection per book (`book_<slug>`), dense (Ollama embeddings) + BM25
sparse vectors, retrieved hybrid with RRF fusion. Ingest runs inside the
backend container (source .docx under gitignored `./data`, artifacts and
the `books/manifest.json` catalog under `RAG_DATA_DIR`):

```bash
docker compose exec backend python -m app.rag.ingest /data/books/my-book.docx --title "My Book"
```

`--title` defaults to the file name stem; the slug (from the title) names
the collection and its BM25 vocab (`<RAG_DATA_DIR>/books/<slug>/vocab.json`).
Re-ingesting the same title replaces that book's collection and manifest
entry. `GET /books` (and `app.rag.books.list_books()`) enumerates the
catalog — slug, title, chunk count, ingest time, embedding model.

The chat's knowledge source is a first-class selection (AVA-47): the UI
"Knowledge Source" dropdown offers **Web Knowledge** (`web_search`, the
default) and **RAG Books** (one entry per ingested book); the selection
rides on each chat message as `knowledge_source` (`"web"` or a book
slug — the legacy `book` field is a deprecated alias) and conditions the
whole turn through one `KnowledgeSource` descriptor
(`backend/app/sources.py`).

Selecting a book switches the chat's knowledge source to that book: only
`book_search` (bound to its Qdrant collection) is registered
for the turn, and the decision model gates on a purpose-built question —
*does this message ask for content from the selected book?* — so
questions about the book (fresh or mid-conversation, including author
and title metadata, and elaborations like "tell me more") route to
`book_search` and stay excerpt-grounded, while small talk, conversation
follow-ups, and off-book questions stay direct answers. The book prompt
stack frames answers as coming from the selected book. Short metadata
questions ("Who wrote", "what is the title of this book?") are expanded
with the bound book title before retrieval so the title page / About the
Author chunk surfaces first; content questions are unchanged.

## Protocol

WebSocket `/ws`, JSON text frames:

| Dir | Type | Payload |
|---|---|---|
| Dir | Type | Payload |
|---|---|---|
| C→S | `speak` | `{text, utt_id?, voice?, style?, face_params?, bs_multipliers?}` — voice = Kokoro pack id (`GET /voices`), style = A2F motion preset (`GET /styles`); `face_params`/`bs_multipliers` = tuning-panel slider overlay (clamped to the `GET /styles` control catalog, applied from the next sentence; absent = preset only). Unknown ids/keys are dropped with a server-side warning |
| C→S | `chat` | same fields as `speak`, plus optional per-request `thinking: true\|false`, or a leading `/thinking` / `/nothinking` directive in `text` (stripped before routing/history), and optional `knowledge_source` (`"web"` — the default, also when absent — or a book slug from `GET /books`; the turn serves `book_search` bound to that book **instead of** `web_search`, and the decision model gates on whether the message asks for content from the selected book, so book questions route to `book_search` while small talk stays direct; the legacy `book` field is a deprecated alias with the same semantics, `knowledge_source` wins when both are sent; unknown slugs are ignored with a server-side warning) — the text goes to the avatar's LLM instead; the reply streams back as ordinary utterance messages, one sentence at a time, while the LLM is still generating. `thinking` is forwarded to llama.cpp as `chat_template_kwargs.enable_thinking`; it only changes behavior on models whose chat template has a thinking switch (the default LFM2-8B-A1B has none) |
| C→S | `cancel` | barge-in |
| S→C | `begin` | `{utt_id, sample_rate, shapes: ARKit52}` |
| S→C | `sentence` | `{utt_id, index, duration_ms, audio_b64}` (WAV, 16-bit PCM mono) |
| S→C | `face` | `{utt_id, t_ms, w: [52 floats]}` index-aligned to `shapes` |
| S→C | `state` | `{state: thinking\|speaking\|idle}` |
| S→C | `agent_text` | `{utt_id, text}` — one completed LLM sentence (chat mode; for the transcript UI) |
| S→C | `agent_search` | `{utt_id, call_id, status: searching\|complete\|error, query, results: [{title, url, snippet}], tool?}` — retrieval activity for the transcript; `tool` names the producing tool (`book_search` vs `web_search`), omitted when empty |
| S→C | `end` | `{utt_id}` |
| S→C | `error` | `{message}` |

Sync model: **audio clock is master**. The client schedules sentence WAVs on
the Web Audio clock and applies face frames at `t0 + t_ms`, interpolating
between the ~30 fps frames at the render rate. Barge-in flushes both buffers.

## Swapping characters

1. Drop an ARKit-rigged GLB into `frontend/public/characters/`.
2. In the UI, pick "ARKit GLB" and enter `/characters/<name>.glb`
   (or set `VITE_CHARACTER_GLB`).

No code changes. The loader matches morph names case-insensitively and reports
how many of the 52 shapes it matched (check the console).

## Wiring up Audio2Face-3D

See `backend/a2f-helper/README.md`. Short version: build a small C++ bridge
against the Audio2Face-3D-SDK that takes a WAV and emits JSONL
`{"t_ms": …, "w": [52 floats]}`, place it at a path, set `A2F_BRIDGE_PATH`,
and the backend uses it automatically (with rule-based fallback).

## Kokoro TTS (real voice)

The Docker image ships Kokoro and uses it by default (`TTS_ENGINE=auto`).
The first utterance downloads the Kokoro-82M weights (~330 MB) into the
`models` volume. The image uses **CPU-only PyTorch** (the server GPU is
reserved for other workloads); 82M runs comfortably on CPU.

**Voices:** `GET /voices` lists the 28 English voice packs (US/UK × male/
female) for the UI dropdown; the selected voice rides along on each `speak`
message. Only `af_heart` is pre-downloaded with the model — each additional
voice pulls a few MB from the HF repo on first use and is cached in the
`models` volume thereafter. Kokoro-82M has **no Australian voices** (English
accents are US and UK only); closest male read: `bm_george` / `bm_daniel` /
`bm_fable` / `bm_lewis`. Catalog: `backend/app/tts/voices.py`.

Local (non-Docker) install:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only torch
pip install kokoro "misaki[en]" soundfile
TTS_ENGINE=kokoro uvicorn app.main:app --port 8000
```

## Uncanny-valley test protocol

This spike exists to make that call empirically:
1. Run with **rule-based** source + procedural avatar (baseline sanity).
2. Build the A2F bridge; run **A2F + 2–3 realistic ARKit GLB characters**
   (Avaturn, Avatar SDK, TurboSquid) in this scene.
3. Judge with the lighting as shipped here (ACES + 3-point). Flat lighting
   unfairly penalizes realistic meshes — don't test A2F under bad light.
4. Watch for: dead eyes (blinks are procedural here), still head (idle sway is
   on), timing lag at utterance start, plastic skin.
5. If photoreal loses → set the UI to a stylized GLB/VRM character. The
   protocol doesn't change; add a VRM renderer behind `AvatarRenderer` later.

## Known limitations (spike scope)

- Stub TTS is tones, not speech (fallback only — the Docker image ships
  Kokoro, so you should hear real voice by default).
- Rule-based source uses a naive grapheme heuristic with estimated timing;
  production should use TTS-frontend phoneme timings (misaki/espeak) or A2F.
- Face frames stream to the client incrementally as the NIM produces them
  (2026-12-23, "Level 1"), so the mouth tracks audio from the first
  syllable; audio is still delivered as one WAV per sentence. Level 2
  upgrade path: interleave TTS audio chunks as they are produced (design in
  HANDOFF.md "Roadmap: Level 2").
- Agent loop (chat): browser Web Speech API for STT (Chrome/Edge only;
  the browser vendor's cloud processes the audio; no echo cancellation —
  use headphones or push-to-talk between avatar pauses), local llama.cpp
  LLM on the same GPU as the NIM (LFM2-8B-A1B MoE by default — swap via
  `LLM_HF_REPO`), sentence-streamed into the existing TTS+face pipeline so
  the avatar starts talking from the first sentence. History is bounded
  per session; barge-in cancels between sentences. "Say" mode speaks text
  verbatim (testing / A-B).
- Cancel takes effect between sentences, not mid-sentence.
- Level 2 (streamed TTS audio, paced NIM feeding, mid-sentence cancel)
  is the next pipeline step — design in HANDOFF.md "Roadmap: Level 2".
