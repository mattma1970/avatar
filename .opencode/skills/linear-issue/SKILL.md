---
name: Linear Issue Authoring
description: Create and refine Linear issues that a coding agent can implement and verify autonomously — goal, context, acceptance criteria, verification plan, and test guidance for the Avatar Agent repo. Use when filing tickets, breaking down projects, handling mid-ticket follow-ups, or turning thin requests into implementable issues.
---

# linear-issue — writing issues an agent can run with

The standard for Linear issues in team `AVA`: **a competent agent with repo
access, given only the issue and its links, can implement and verify it
without guessing.** File via the `linear` MCP. Some issues legitimately
can't reach that bar (user judgment, open research) — that's allowed, but
the issue must *say so* explicitly.

## When to use

- **Creating issues**: planning sessions, the user asks to file work, or
  mid-ticket discoveries (`AGENTS.md` rule: adjacent work becomes linked
  issues, never silent scope creep).
- **Refining thin issues**: an existing issue missing AC or context gets
  upgraded to this standard *before* implementation starts.
- **Breaking down work**: a project becomes a parent issue + implementable
  sub-issues (the parent carries the plan, children carry the slices).

## The issue anatomy

Follow `references/issue-template.md`. Sections, in order:

1. **Goal / Why** — 1–3 sentences: what changes and why it matters. Link
   the pillar/project when it clarifies intent.
2. **Context** — what exists today: code paths, current behavior, the
   relevant `SPEC.md` section, `HANDOFF.md` gotchas. Constraints (VRAM,
   A/B ground rules, NIM restart coordination, browser support). The
   implementer should not have to re-derive any of it.
3. **Acceptance criteria** — a checklist of 3–6 items. More → split the
   issue.
4. **Verification plan** — which existing gates prove it, plus any *new*
   test the issue warrants (see Test guidance).
5. **Out of scope** — the fence against scope creep.
6. **Links** — parent, project, related/blocking issues (set as Linear
   fields, not prose).

Metadata: labels (`frontend` / `backend` / `nim` / `judgment`), priority,
assignee, and state **Todo** (not Backlog) when queued for agent work —
Backlog means parked.

## Acceptance-criteria rules (the heart of autonomy)

- Each AC is an **observable, binary outcome with its verification named**:
  - "`tsc --noEmit` passes clean"
  - "`GET /health` reports `face_source: audio2face-3d-nim`"
  - "dump `--reuse` replay is byte-identical to the baseline (126/126
    frames, 0 mismatches)"
  - "TTFA ≤ 800 ms p50 on the standard sentence via `ws_stream_probe`"
- **Ban vague verbs**: "works well", "feels natural", "is robust",
  "handles errors gracefully". Either make it measurable or mark it:
  `- [ ] (judgment) gaze feels natural in the browser — needs the user`
- **Every AC has a verification method.** If you can't name one, the AC is
  wrong — or it's judgment. Decide which before filing.
- **Don't write implementation steps as AC.** "Add a `final` flag to the
  sentence message" is a design choice, not acceptance — unless the ticket
  is specifically about that observable behavior.

## Test guidance — when warranted

Specify the test **in the issue**, not improvised at implementation time:

| Situation | Warranted test | Repo pattern |
|---|---|---|
| Pure logic | Unit tests | pytest (e.g. the sentence chunker's tests) |
| Regression-prone pipeline behavior | Replay regression | capture a baseline artifact, assert the new path reproduces it (the byte-identical dump replay is the model) |
| Face-path quality | A/B dump protocol | standard sentence + fixed voice + `face_report` vs a baseline — this *is* the test |
| Frontend behavior with a headless repro | Smoke test | `frontend/.smoke/*.mjs` (esbuild bundle → node → assertions; see `glitch_hunt.mjs`) |
| Config / docs / visual-only | None | live-stack check or judgment AC instead |

Rule of thumb: **if a regression here would be embarrassing and no existing
gate catches it, the verification plan must add the gate that would.**

## Pre-flight (before filing)

1. **Only-the-issue test**: could an agent implement and verify from the
   issue + its links alone? If not → add context, or split.
2. Every AC has a named verification or an explicit `(judgment)` mark.
3. The scope fits one PR; if not → sub-issues under a parent.
4. Labels / priority / state / assignee set; parent + project wired.
5. Judgment-dependent tickets are fine to file, but the description leads
   with what's needed from the user and carries the `judgment` label.

## Filing mechanics (linear MCP)

- Create: `CreateIssue` — team `AVA`, description from the template, state
  Todo, assignee when queued.
- Sub-issue: set `parent` on the child; keep the parent as the plan.
- Refine: `UpdateIssue` (description, links, labels) — and comment the
  rationale when changing an existing issue's AC.

See `references/example-issue.md` for a filled-in real example.
