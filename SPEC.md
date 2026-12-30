# Avatar Agent — Technical Spec

Status: v0.1, 2026-12-26. The technical contract for the product shape
in `VISION.md`. Canonical message definitions live in
`backend/app/protocol.py` — this spec is the readable layer above the
code and changes with it; when they disagree, the code wins and this
file gets a PR.

## 1. System architecture

```
 BROWSER CLIENT                     BACKEND (per session)               GPU BOX
 ─────────────                      ────────────────────               ────────
 avatar renderer  ◄── ACP over ──►  orchestrator ──┬── brain: LLM        A2F-3D NIM
 (Three.js; ARKit                    (async;         │  (llama.cpp local, (gRPC :52000,
 morphs, RPM body                    per-session    │  OpenAI-compatible 52 blendshapes,
 anims, gaze, HUD)                   state;         │  + RAG retrieval    streamed via the
 audio player                        sentence       │   — Next horizon)   incremental client)
 (slot-chained,                      streaming;     ├── TTS: Kokoro
 audio is the                        cancel/        │  (28 voice packs)
 clock master)                       barge-in)      └── face source: NIM client
 STT capture                             │              (gRPC, causal resampler,
 (MVP: Web Speech                        └── REST: /health /voices /styles  FACE_FPS-dense)
 push-to-talk; later:                              (POST /styles — custom actors)
 streaming mic → server)
```

Roles:

- **Client — the durable product.** Rendering, playback, STT capture,
  UX (transcript, persona pickers, HUD). Must tolerate streamed/partial
  data: slot-chained audio, utterance-absolute face frames,
  hold-last-pose across gaps.
- **Orchestrator — the seam, server side.** Per-session state; turns a
  brain stream into sentences; fans each sentence out to TTS (audio)
  and the NIM (face); relays both incrementally; owns cancel/barge-in;
  pushes agent state (idle / listening / thinking / speaking).
- **Brain — pluggable.** Today: an OpenAI-compatible chat-completions
  stream + a sentence chunker (terminal punctuation; 140-char
  word-boundary flush). Next: retrieval-augmented — grounded prompt,
  per-sentence source metadata for citations, refusal-when-ungrounded.
  Contract: an async generator of sentences (+ metadata), per-session
  bounded history.
- **Knowledge — pluggable, Next.** Per-deployment corpus. Interface:
  `retrieve(query) → passages + document refs`. First deployment: this
  repo's own docs (the dogfood KB).
- **Persona — pluggable, exists today.** Character GLB + voice + actor
  preset + tuning overlay + custom actors. Today: client-side
  localStorage + per-utterance params. Product: per-deployment config.
- **Face source — GPU lip-sync.** A2F-3D NIM over gRPC (streaming,
  incremental resampling to FACE_FPS); the phoneme-table source is the
  control group and the degraded mode.

## 2. The Avatar Client Protocol (ACP)

One WebSocket, JSON messages, base64 audio. Canonical definitions:
`backend/app/protocol.py`.

Client → server:

| type | fields | meaning |
|---|---|---|
| `chat` | `text`; optional `voice`, `style`, `face_params`, `bs_multipliers`, `knowledge_source` | LLM reply, spoken by the avatar. `knowledge_source` = `"web"` (default, also when absent) or a book slug from `GET /books`: the turn serves `book_search` bound to that book instead of `web_search`; book turns register only `book_search` and the decision model gates on whether the message asks for content from the selected book. The legacy `book` field is a deprecated alias |
| `speak` | same | verbatim speech (testing / A-B) |
| `cancel` | — | barge-in: stop everything; client resets player + face |
| `ping` | — | keepalive (`pong` back) |

Server → client:

| type | fields | meaning |
|---|---|---|
| `begin` | `utt_id`, `sample_rate`, `shapes` (52 names) | utterance starts; client resets |
| `sentence` | `utt_id`, `index`, `duration_ms`, `audio_b64` | one sentence of audio (slot `index`) |
| `face` | `utt_id`, `frames` `[[t_ms, w0..w51], …]` | dense 52-blendshape batches, utterance-absolute ms |
| `state` | `state`: `thinking` \| `speaking` \| `idle` | drives body clips + the status pill |
| `agent_text` | `utt_id`, `text` | a completed LLM sentence (transcript) |
| `end` | `utt_id` | utterance finished |
| `error` | `message` | user-facing failure |

REST: `GET /health` (active source + fps + engines), `GET /voices`,
`GET /styles`, `POST /styles` (save custom actors), `GET /books`
(ingested book catalog for chat-turn book selection).

**Stability rules.** The client is the durable asset and embedded
widgets make clients hard to redeploy — the protocol is its contract:

1. **Additive changes only**: new optional fields, new message types.
   Never repurpose an existing field.
2. **Invariants the client already relies on**: audio slots chain in
   order; face frames are utterance-absolute; `begin` resets player +
   face buffers; face batches may lead or lag their audio
   (hold-last-pose covers gaps); `end` closes the utterance.
3. Level 2 (AVA-4..8) adds chunked sentence audio (a `final` flag or an
   `audio_chunk` type) — designed to need NO client redesign. Treat
   that as the first test of rule 1.
4. **Freeze point**: ACP v1 freezes when the embeddable-widget project
   starts (Next horizon). After freeze, breaking changes require a
   protocol version field.

## 3. The swappable seams

The product boundary. Each seam: today's implementation → product
target.

| Seam | Today | Product target |
|---|---|---|
| **Brain** | OpenAI-compatible SSE client (llama.cpp local; any provider works) + sentence chunker | + retrieval: grounded prompt, per-sentence source metadata, refusal-when-ungrounded |
| **Knowledge** | none (LLM world knowledge only) | per-deployment corpus; `retrieve(query) → passages + refs`; dogfood KB = this repo's docs |
| **Persona** | client localStorage + per-utterance params (character / voice / actor / tuning) | per-deployment config (character, voice, actor, custom actor, resting pose) |
| **Face source** | A2F-3D NIM (gRPC); phoneme fallback | same + a degraded-mode policy for scale-out |
| **Deployment** | localhost, single session, `.env`-pinned | single-tenant or multi-tenant — deliberately open; session-scoped state + per-deployment persona/KB are the multi-tenant seeds, nothing forecloses either |

**Brain tool-calling support — verified 2026-12-26** (LFM2-8B-A1B Q4_K_M via
llama.cpp `--jinja`): the model implements the OpenAI tool-call schema end
to end. Native function calling is a trained capability (Liquid AI docs);
the chat template translates OpenAI `tools` JSON ↔ the model's Pythonic
`<|tool_call_*>` token format. Live-verified on our stack: proper
`finish_reason: tool_calls` with clean JSON arguments; streaming deltas
follow the standard fragmented-arguments format (accumulate by `index`);
the tool-result round trip (`role: "tool"` + `tool_call_id`) produces a
natural final answer. Two limitations, both fine for the thin-loop plan:
**no parallel calls per turn** (one call per turn — design the loop
sequential, ~4-iteration bound) and **`tool_choice` forcing is not
enforced** (never depend on `required`). Official guidance: pass tools in
the `tools` field only — never paste schemas into the system prompt.
Upgrade path in the same VRAM slot: LFM2.5-8B-A1B (128K context, faster
tool calling) via `LLM_HF_REPO`.

## 4. Non-functional requirements

**Latency budget (local deployment, MVP).** STT-final → first sentence
≤ ~300 ms (LLM TTFT); sentence → audio ≤ ~700 ms (Kokoro); face batch
lead ~34 ms. Measured end-to-end TTFA ~500 ms (player lead 150 ms).
Dogfood MVP target: **TTFA ≤ 1.5 s p50**. Remote deployments add RTT —
measure during the dogfood.

**Concurrency & cost.** One 24 GB GPU ≈ one comfortable concurrent
session today: NIM ~5.5 GB VRAM (TRT engines stay resident) + local
LLM ~5 GB + KV cache. Unmeasured: NIM `ProcessAudioStream`
multi-stream throughput. Scaling levers, in evaluation order:
(1) brain via external API (decouples the LLM from the GPU),
(2) NIM multi-stream measurement, (3) GPU pooling, (4) degraded-mode
face (phoneme source) for overflow. Numbers due: dogfood MVP.

**Quality gates.** Per-character face quality is measured, not vibes'd:
the dump tooling (`backend/scripts/dump_utterance.py --reuse`,
`scripts/face_report.py`), the standard sentence, a fixed voice (A/B
ground rules — pinned in Linear). A deployment checklist includes a
baseline dump for its character.

**Browser support (MVP).** Voice-in: Chrome/Edge (Web Speech).
Rendering: any modern browser (WebGL2). Voice-in elsewhere falls back
to text input (the avatar still speaks).

## 5. Spike → product work map

**Reusable as-is:** the avatar renderer (ARKit morphs, RPM bodies,
gaze), the slot-chained player, the NIM streaming client, Kokoro TTS +
voice catalog, the actor / custom-actor system, dump/A-B QA tooling,
the agent loop, the WS orchestration skeleton.

**Needs work for product:** session model (single global session →
per-session, per-deployment); persona persistence (localStorage →
deployment config); transport (localhost WS with no auth/origins →
embeddable widget: auth, allowed origins, hosting); brain (add
retrieval + citation metadata + refusal policy); history (in-memory
bounded → persistent per-deployment conversations).

**Deliberate stopgaps (each with its replacement):** browser Web Speech
STT (→ AVA-10 server-side STT); push-to-talk release boundary (→ AVA-9
VAD end-of-speech); one-GPU-one-session (→ the concurrency levers).

**Throwaway:** little — the spike was fortunately shaped. Candidates:
vite dev-proxy conveniences, the `.env` single-style pinning.

## 6. Non-goals (v1)

Multi-tenant tenancy machinery, billing, mobile native apps,
photorealistic humans (stylized RPM is the lane), emotion recognition
from the customer's voice, autonomous actions without confirmation.

## 7. Change log

- 2026-12-26 v0.1 — first draft, from the spike state + the vision
  discussion (dogfood KB, voice-first MVP, deployment model open).
