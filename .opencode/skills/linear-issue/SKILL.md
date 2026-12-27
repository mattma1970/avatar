---
name: Linear Issue Authoring
description: Create and refine Linear issues that a coding agent can implement and verify autonomously — goal, context, acceptance criteria, verification plan, and test guidance for the Avatar Agent repo. Use when filing tickets, breaking down projects, handling mid-ticket follow-ups, or turning thin requests into implementable issues.
---

# linear-issue — writing issues an agent can run with

The standard for Linear issues in team `AVA`: **a competent agent with
repo access, given only the issue and its links, can implement and verify
it without guessing.** File via the `linear` MCP. Some issues legitimately
can't reach that bar (user judgment, open research) — allowed, but the
issue must *say so*.

**A ticket is a contract, not a plan.** Pin observable behavior and the
verification; leave the design to the implementer. Context must be
*sufficient to avoid re-derivation* — never a design doc. Over-specified
tickets ossify decisions the implementer is better placed to make.

## When to use

- **Creating issues**: planning sessions, the user asks to file work, or
  mid-ticket discoveries (`AGENTS.md` rule: adjacent work becomes linked
  issues, never silent scope creep).
- **Refining thin issues**: an existing issue missing AC or context gets
  upgraded to this standard *before* implementation starts.
- **Breaking down work**: a project becomes a parent issue + implementable
  sub-issues (the parent carries the plan, children carry the slices;
  parent AC = the union of child AC).

## The issue anatomy

**Title**: outcome-oriented imperative — "TTFA drops to first-chunk
latency" beats "TTS improvements". Then the description sections
(`references/issue-template.md`):

1. **Goal / Why** — 1–3 sentences: what changes and why it matters. Link
   the pillar/project when it clarifies intent.
2. **Context** — claims with pointers + observe-today commands (see
   Context style below). The implementer should not re-derive anything.
3. **Acceptance criteria** — a checklist of 3–6 items (rules below).
4. **Verification plan** — which existing gates prove it, plus any *new*
   test the issue warrants (Test guidance).
5. **Known unknowns** — what must be probed and whether it gates the
   work. If the ticket is research-shaped, time-box it as a **spike**:
   the deliverable is a findings comment/doc + follow-up tickets, not
   code.
6. **Out of scope** — the fence against scope creep.
7. **Links** — parent, project, related/blocking (Linear fields, not
   prose).

Metadata: labels (`frontend` / `backend` / `nim` / `judgment`), priority,
assignee, and state **Todo** (not Backlog) when queued for agent work —
Backlog means parked.

## Context style — agents read differently

Context entries are **claims with pointers**: `kokoro_tts.py:46–67
flattens KPipeline chunks into one WAV` — locatable, verifiable, cheap.
Where possible add an *observe-today* command (`curl localhost:8000/health`,
`node frontend/.smoke/glitch_hunt.mjs`) so the implementer confirms the
claim before changing it. Anything a `SPEC.md`/`HANDOFF.md` section already
says: link it, don't restate it. No essays.

## Acceptance-criteria rules (the heart of autonomy)

- Each AC is an **observable, binary outcome with its verification named**:
  - "`tsc --noEmit` passes clean"
  - "`GET /health` reports `face_source: audio2face-3d-nim`"
  - "dump `--reuse` replay is byte-identical to the baseline (126/126
    frames, 0 mismatches)"
  - "TTFA ≤ 800 ms p50 on the standard sentence via `ws_stream_probe`"
- **Ban vague verbs**: "works well", "feels natural", "is robust",
  "handles errors gracefully". Make it measurable, or mark it:
  `- [ ] (judgment) gaze feels natural in the browser — needs the user`
- **Every AC has a verification method.** Can't name one → the AC is
  wrong, or it's judgment. Decide before filing.
- **Don't write implementation steps as AC** — "add a `final` flag" is a
  design choice, not acceptance, unless the ticket is about that behavior.

## When reality disagrees with the ticket

Issues are hypotheses about scope. When implementation shows the AC was
*wrong* (not merely hard):

1. Stop and comment the finding on the issue, with evidence.
2. Amend the AC (or split the issue) — agree with the user first for
   Medium-and-up scope; trivial corrections may be amended with a note.
3. Update the issue description so the ticket stays the truth.

Never quietly implement something different from the written AC; never
file a follow-up that silently supersedes its parent's AC.

## Test guidance — when warranted

Specify the test **in the issue**, not improvised at implementation time:

| Situation | Warranted test | Repo pattern |
|---|---|---|
| Pure logic | Unit tests | pytest (e.g. the sentence chunker's tests) |
| Regression-prone pipeline behavior | Replay regression | capture a baseline artifact, assert the new path reproduces it (the byte-identical dump replay is the model) |
| Face-path quality | A/B dump protocol | standard sentence + fixed voice + `face_report` vs a baseline — this *is* the test |
| Frontend behavior with a headless repro | Smoke test | `frontend/.smoke/*.mjs` (esbuild bundle → node → assertions; see `glitch_hunt.mjs`) |
| **Bug fix** | **Repro test first** | write the failing test that reproduces the bug (red) → fix → green; the AC *is* the test: "repro test passes; it failed on `<commit>`" |
| Config / docs / visual-only | None | live-stack check or judgment AC instead |

Rule of thumb: **if a regression here would be embarrassing and no existing
gate catches it, the verification plan must add the gate that would.**

## Judgment ACs are the user's queue

Keep each one specific: what to look at, what "good" means, what to
compare against, how long the sitting takes. They surface via the
`judgment` label filter — a vague "looks natural" wastes a sitting; a
protocol ("watch 30 s of idle then a gesture; compare eye contact with
and without the Gaze panel") earns one.

## Smells (fix before filing)

- AC restates the title, or two criteria glued with "and" → split them
- Verification says "manually check" with no named command or procedure
- 8+ AC, or the verification plan names two subsystems → split the issue
- Context with no file/line pointers — a brain-dump, not claims
- Implementation steps posing as AC ("add a flag…", "refactor X…")
- "Handles X gracefully" — make it measurable or mark it judgment
- A judgment AC that doesn't say what the user is judging

## Pre-flight (before filing)

1. **Only-the-issue test**: could an agent implement and verify from the
   issue + its links alone? If not → add context, or split.
2. Every AC has a named verification or an explicit `(judgment)` mark.
3. The scope fits one PR; if not → sub-issues under a parent.
4. Labels / priority / state / assignee set; parent + project wired.
5. Judgment-dependent tickets lead with what's needed from the user.

## Filing mechanics (linear MCP)

- Create: `CreateIssue` — team `AVA`, description from the template, state
  Todo, assignee when queued.
- Sub-issue: set `parent` on the child; keep the parent as the plan.
- Refine: `UpdateIssue` (description, links, labels) — comment the
  rationale when changing an existing issue's AC.
- A Linear-native **"Agent-implementable ticket"** issue template exists
  in the UI for human filing — keep it in sync when this standard changes.

## References

- `references/issue-template.md` — copy-paste description body
- `references/example-issue.md` — a filled-in issue (AVA-4 shape)
- `references/before-after.md` — upgrading a thin issue, annotated
