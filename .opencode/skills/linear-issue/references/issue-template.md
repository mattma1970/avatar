# Issue description template

Markdown for the Linear **description** field. The title, links, labels,
priority, parent, and project go in Linear's fields, not the body.

**Title**: outcome-oriented imperative — "TTFA drops to first-chunk
latency", not "TTS improvements".

```markdown
## Goal

<1–3 sentences: what changes, why it matters. Link the pillar/project
when it clarifies intent.>

## Context

- Claim + pointer: <file:lines — what it does today> (e.g.
  `kokoro_tts.py:46-67 flattens KPipeline chunks into one WAV`)
- Observe today: <a command that shows current behavior> (e.g.
  `curl localhost:8000/health`, `node frontend/.smoke/x.mjs`)
- Relevant docs: SPEC.md §…, HANDOFF.md §… (link, don't restate)
- Constraints: <VRAM / A-B ground rules / NIM restart coordination /
  browser support / anything that bounds the design>

## Acceptance criteria

- [ ] <observable, binary outcome — verification named inline>
- [ ] <…>
- [ ] (judgment) <what the user judges + a protocol: what to look at,
      what "good" means, how long it takes>

## Verification

- Existing gates that apply: <tsc --noEmit / .smoke tests / live-stack
  check / dump A-B / byte-identical replay regression>
- New test warranted: <yes: what it asserts, which repo pattern> /
  <no: why not>

## Known unknowns

- <what must be probed, and whether it gates the work — or "none">
- <if research-shaped: time-box; deliverable = findings + follow-up
  tickets, not code>

## Out of scope

- <explicitly excluded — the fence against scope creep>
```
