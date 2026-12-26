# Avatar Agent — Vision & Roadmap

Status: v1.0 draft, 2026-12-26. Living document — the product home for
*why* and *what's next*. The *how* lives in `SPEC.md`; the stack in
`README.md`; the session narrative in `HANDOFF.md`; tracking in Linear
(team `AVA`).

## Mission

Give a knowledge base a human face.

Avatar Agent is an embodied customer-service agent: a human-like 3D
avatar customers talk to, which answers grounded in a business's own
content (RAG), shows its sources, hands off to a human when out of its
depth, and eventually acts on the customer's behalf (web search, tool
and MCP integrations, ticketing/CRM actions).

## The product shape

One durable front end, pluggable back ends:

- **The durable asset** — the avatar client + real-time voice pipeline:
  rendering (ARKit morph faces, RPM bodies, gaze), GPU lip-sync
  (Audio2Face-3D), streaming TTS, sub-second latency. This is the hard,
  differentiating technology — and the spike has already de-risked it.
- **The pluggable parts** — the brain (LLM + retrieval), the knowledge
  base (per deployment), the persona (character, voice, actor style).
  These swap per customer. Commodity by design.

The seam between them — the Avatar Client Protocol — is the product
boundary and the most important contract in the codebase (`SPEC.md`).

An observation worth keeping: **the spike accidentally built product
seeds.** The character picker + 28-voice catalog + actor presets +
custom actors are per-customer branding. The dump/A-B tooling is
deployment QA for character quality. The OpenAI-compatible LLM client
is brain portability.

## What the spike proved (as of 2026-12-26)

Evidence, not vibes:

- **GPU lip-sync clears the quality bar.** A2F-3D NIM vs the phoneme
  baseline (same audio): active shapes 8 → 35 of 52, mouth energy
  2.16 → 4.99/s, jawOpen↔audio correlation +0.27 → +0.43. User verdict
  on the first sitting: "really impressive."
- **The streaming pipeline works end to end.** Browser STT → local LLM
  → sentence-streamed TTS + NIM → talking avatar, ~500 ms to first
  audio; face frames arrive ahead of the playhead (first face batch
  34 ms after the sentence message).
- **Presence ships.** Whole-body RPM animation state machine
  (idle/listening/thinking/speaking + gestures), a gaze layer with real
  eye contact, seamless clip looping.
- **Drop-in characters work.** Ready Player Me avatars render and
  lip-sync with zero code changes (Matt, AfroMale), each with
  per-character voice/actor/tuning.

## The four pillars

| Pillar | What it is | Status |
|---|---|---|
| **Presence** | Face quality, body language, gaze, characters | Strong; finishing (Linear AVA-2/3, AVA-12, AVA-15) |
| **Pipeline** | Real-time transport: streaming, voice-in, barge-in | Level 1 shipped; Level 2 designed (AVA-4..8); continuous voice parked (AVA-9..11) |
| **Intelligence** | RAG-grounded answers, citations, guardrails, human handoff | Not started — the core new build |
| **Platform** | Embeddable widget, swappable-backend seam, deployment, concurrency/cost, ops | Single-session localhost today |

## Horizons

**Now — finish the foundation (Presence + Pipeline).**
The judgment sitting (AVA-12), the NIM stylization/diffusion auditions
(AVA-2/3), Level 2 true streaming (AVA-4..8), the gaze tuning pass
(AVA-15). Exit: presence hits the quality bar and TTFA is first-chunk.

**Next — the Intelligence pillar MVP, dogfooded.**
The avatar becomes a support agent for THIS project: the knowledge base
is the repo's own docs (README, HANDOFF, SPEC, code). Voice-first —
mic-in is required from day one; Chrome/Edge Web Speech is the accepted
stopgap until server-side STT lands (AVA-10). Answers are grounded with
visible sources; questions the KB can't answer get an honest "beyond my
docs" + a handoff offer, never a hallucination. The client becomes an
embeddable web widget. Tracked as the RAG brain MVP project in Linear.

**Later — Platform + acting.**
Continuous voice input (VAD/AEC, AVA-9..11); tool use & integrations
(web search, MCP, ticketing/CRM — parked Linear project); the
deployment-model decision (single-tenant vs multi-tenant — deliberately
open until the RAG MVP proves the concept; the seam supports both);
the concurrency/cost story (see Open questions); character authoring at
scale (the ToonGirl lesson: custom characters need ARKit-52 shape keys
authored).

## Success criteria (dogfood MVP)

1. Ask the avatar a question about this project by voice → grounded
   answer, source visible in the transcript (which doc), TTFA ≤ ~1.5 s
   on the local deployment.
2. Ask something the docs can't answer → honest refusal + handoff
   offer, never a hallucinated answer (verified with a probe set of
   known-unanswerable questions).
3. Blind A/B against a plain text chat over the same KB: the avatar
   session is preferred.
4. Face-quality gates hold on the demo character (standard-sentence
   dump + `face_report` within the established bar).

## Open strategic questions

- **Deployment model** — single-tenant per customer vs multi-tenant
  SaaS. Deliberately open until the RAG MVP proves the concept; nothing
  in the seams forecloses either choice (`SPEC.md` §3).
- **Concurrency & cost** — one 24 GB GPU ≈ one comfortable concurrent
  session today (NIM ~5.5 GB + LLM ~5 GB + KV cache). Customer service
  is a volume business. Levers, in evaluation order: brain via external
  API (decouples the LLM from the GPU), NIM multi-stream throughput
  (unmeasured), GPU pooling, degraded-mode face (the phoneme source is
  the control group). First real numbers due during the dogfood MVP.
- **STT roadmap** — Web Speech is Chrome/Edge-only and vendor-cloud.
  Server-side streaming STT (AVA-10) is the exit: privacy, browser
  independence, continuous input.
- **Character supply** — RPM avatars are cheap; custom characters need
  authored ARKit-52 shape keys (the ToonGirl lesson). Per-customer
  character authoring: a service, or self-serve tooling?

## Document map

- `SPEC.md` — the technical contract: architecture, the Avatar Client
  Protocol, the swappable seams, NFRs, the spike → product work map.
- `README.md` — the stack, how to run it.
- `HANDOFF.md` — session narrative: what shipped, diagnostics, gotchas.
- **Linear (team `AVA`)** — tracking: stage projects, labeled backlog,
  the pinned ground-rules doc.
