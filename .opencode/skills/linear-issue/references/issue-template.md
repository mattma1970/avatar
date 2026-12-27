# Issue description template

Markdown for the Linear **description** field. Links, labels, priority,
parent, and project go in Linear's fields, not the body.

```markdown
## Goal

<1–3 sentences: what changes, why it matters. Link the pillar/project
when it clarifies intent.>

## Context

- Today: <current behavior + the code paths that implement it>
- Relevant docs: SPEC.md §…, HANDOFF.md §… (gotchas worth knowing)
- Constraints: <VRAM / A-B ground rules / NIM restart coordination /
  browser support / anything that bounds the design>

## Acceptance criteria

- [ ] <observable, binary outcome — verification named inline>
- [ ] <…>
- [ ] <…>
- [ ] (judgment) <needs the user's eyes — only if unavoidable, and say
      exactly what they're judging>

## Verification

- Existing gates that apply: <tsc --noEmit / .smoke tests / live-stack
  check / dump A-B / byte-identical replay regression>
- New test warranted: <yes: what it asserts, which repo pattern> / <no:
  why not>

## Out of scope

- <explicitly excluded — the fence against scope creep>
```
