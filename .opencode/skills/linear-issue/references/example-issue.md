# Example: an issue written to the standard

This is AVA-4 as it would be filed to the `linear-issue` standard (the
real issue carries the same content, lightly compressed). Note how every
AC names its own verification, the context spares the implementer all
re-derivation, and the verification plan predicts the regression risk.

---

## Goal

Drop time-to-first-audio from full-sentence TTS (~670 ms measured on the
standard sentence) to first-chunk latency (~200–300 ms) by interleaving
TTS chunk production with playback and NIM feeding. This is the first
milestone of the Level 2 project — the pipeline change that makes the
avatar feel conversational rather than turn-based.

## Context

- Today `backend/app/tts/kokoro_tts.py` (~lines 46–67) iterates KPipeline,
  which already yields audio chunk-by-chunk with per-word timestamps
  (misaki `join_timestamps`), then flattens everything into one WAV.
- The NIM client already streams incrementally
  (`a2f_nim.py::generate_stream()` — incremental causal resampler, ~8×
  real-time headroom) and the player already chains slots
  (`enqueueOne` schedules each buffer after the previous ends) — so
  neither end needs redesign; this ticket is the plumbing between them.
- **Gotcha (HANDOFF)**: misaki timestamps are *chunk-relative*; the
  flattening code shows the offset-accumulation arithmetic to copy.
- **Gotcha (HANDOFF)**: misaki leaves some tokens' timestamps `None`
  (quotes/numbers) — the guarded per-token loop must survive that.
- Constraint: dumps must keep the joined-WAV shape or A/B tooling breaks.
- Design record: `HANDOFF.md` » "Roadmap: Level 2" (piece 1).

## Acceptance criteria

- [ ] A generator API yields `(pcm_chunk, word_spans, final_flag)` tuples
      without collecting the full sentence — verified by a pytest that
      feeds a two-sentence input and asserts: first chunk arrives before
      synthesis completes, concatenation equals the old flattened output.
- [ ] Word-span timestamps are utterance-absolute — verified by the same
      test asserting monotonic non-negative times across chunk boundaries
      (including a quote/number sentence for the `None`-timestamp guard).
- [ ] `dump_utterance --reuse` on the phoneme-baseline audio through the
      new path is byte-identical to the existing baseline dump
      (126/126 frames, 0 mismatches) — replay regression.
- [ ] `tsc --noEmit` unchanged (frontend untouched in this slice).

## Verification

- New unit tests: pytest in `backend/tests/` (pattern: the sentence
  chunker tests) — the byte-equality + monotonicity assertions above.
- Replay regression: the dump `--reuse` comparison above.
- Existing gates: backend image rebuild + a live chat turn on :8080 to
  hear the first chunk start early (qualitative, evidence via
  `ws_stream_probe` timings in the follow-up wire-protocol ticket).

## Out of scope

- Wire protocol / client changes (next ticket: AVA-5).
- Paced NIM feeding (AVA-6) — this ticket may still dump PCM at full
  gRPC speed.

---
