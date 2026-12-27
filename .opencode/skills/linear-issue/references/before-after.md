# Before → after: upgrading a thin issue

The transformation is where the standard earns its keep. Real first
drafts look like the "before" — the skill's job is turning them into the
"after" without losing the requester's intent.

## Before (a realistic first draft)

> **Title:** Improve TTS streaming
>
> The avatar takes too long to start talking after I finish speaking.
> Maybe we could chunk the audio? Also the NIM feeding might need work.
> And we should measure it somehow.

Smells: no AC; the design is embedded in the request ("maybe chunk");
unbounded ("also… and…"); no verification; no pointers; a title that
describes an area, not an outcome.

## After (same intent, one PR of work)

> **Title:** TTFA drops to first-chunk latency via chunked TTS
>
> **Goal** — cut time-to-first-audio from full-sentence synthesis to the
> first chunk, so replies start while the LLM is still generating.
> (Level 2 project, milestone 1.)
>
> **Context** — `kokoro_tts.py:46–67` already iterates KPipeline chunks
> (with per-word timestamps) and flattens them into one WAV. Observe
> today: `ws_stream_probe` shows ~670 ms TTFA on the standard sentence.
> Gotcha: misaki timestamps are chunk-relative (accumulation pattern in
> the same function); some tokens' timestamps are `None`
> (HANDOFF §agent loop).
>
> **AC**
> - [ ] Generator yields `(pcm, word_spans, final)` without collecting
>       the sentence — pytest: first chunk arrives before synthesis
>       completes; concatenation equals the old flattened output.
> - [ ] Word spans are utterance-absolute — same test asserts
>       monotonic times across chunk boundaries, including a
>       quote/number sentence (the `None` guard).
> - [ ] `dump_utterance --reuse` replay is byte-identical to the
>       baseline (126/126 frames, 0 mismatches).
>
> **Known unknowns** — none gating; pacing interaction is AVA-6's, not
> this ticket's.
>
> **Out of scope** — wire protocol (AVA-5); paced NIM feeding (AVA-6).

## What changed, and why it matters

| Before | After | Principle |
|---|---|---|
| "takes too long" | "~670 ms via `ws_stream_probe`" | vague complaint → measured claim the implementer can re-run |
| "maybe chunk the audio?" | moved to Context as a claim + pointer | design *hints* live in context; the contract stays behavioral |
| "also the NIM feeding" | split → AVA-6 | the "and" smell becomes a sibling ticket |
| "we should measure it" | AC with the tool + a threshold | "should" becomes a binary, named verification |
| (nothing) | Known unknowns section | names what must be probed instead of discovering it mid-PR |
| (nothing) | Out of scope fence | the reviewer can reject scope, not just hope |
