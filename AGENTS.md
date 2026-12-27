# AGENTS.md — agent working instructions (Linear is the control plane)

Repo: **Avatar Agent** — `VISION.md` (product + roadmap), `SPEC.md`
(technical contract), `HANDOFF.md` (session narrative + gotchas),
`README.md` (stack + running). **Linear (team `AVA`) is the single source
of truth for open work and its status.** Your job: take a Linear issue
from selection to merged, end to end, following this workflow.

The `linear` MCP server is connected (it runs as the workspace owner,
mattma1970) and `gh` is authenticated for pull requests. Use them; do not
improvise other tracking. Do not re-plan work from `HANDOFF.md`'s history —
read the docs for context, read Linear for status.

## Golden rules

1. **Acceptance criteria are the definition of done.** If the issue has no
   AC, agree them with the user and write them into the issue *before*
   implementing — to the `linear-issue` standard (skill: `@linear-issue`).
2. **Never silently expand scope.** Adjacent work discovered mid-ticket
   becomes new issues (or sub-issues), linked from the PR.
3. **Verify before you claim.** Run this repo's gates (below) and put the
   evidence in the PR body — output, numbers, diffs.
4. **Face-quality work obeys the A/B ground rules** (pinned Linear doc):
   same sentence AND same voice; the first recording is the baseline.
5. **Escalate early.** Blocked, ambiguous, or `judgment`-labeled work goes
   back to the user with a comment on the issue — never a guess.

## The workflow

### 1 · Select

- User gives an ID (`AVA-n`) or a title → retrieve that issue directly.
- Otherwise: list issues assigned to mattma1970 in **Todo** or
  **In Progress**, take the highest-priority one. If none are assigned,
  *propose* the highest-priority item from the Planned projects and
  confirm with the user before starting.

### 2 · Read context (before any code)

- The issue in full: description, AC, comments (decisions live there),
  labels, priority.
- **Parent chain**: if it is a sub-issue, read the parent — it carries the
  plan. Read its project's description + content too.
- Linked issues (blocks / blocked-by / related) — respect blockers.
- Repo docs for the area: `SPEC.md` (architecture, the Avatar Client
  Protocol, seams, NFRs), `HANDOFF.md` (the relevant gotchas), `README.md`.
- If the ticket needs live verification: `docker compose ps` +
  `curl localhost:8000/health` (expect face source `audio2face-3d-nim`).

### 3 · Start

- Linear: assign mattma1970 if unassigned; state → **In Progress**.
- Branch from fresh main:
  `git fetch origin && git switch -c ava-<n>/<short-slug>`
  (e.g. `ava-4/chunked-tts-generator-api`).

### 4 · Implement

- Match the area's existing style, naming, and patterns.
- Build verification alongside — the repo has harnesses, use them:
  - Frontend: `cd frontend && ./node_modules/.bin/tsc --noEmit`; smoke
    tests in `frontend/.smoke/*.mjs` (bundles are generated — see the
    `.gitignore` note).
  - Backend: rebuild + restart containers for anything serving-facing.
  - Face path: `backend/scripts/dump_utterance.py --reuse` +
    `scripts/face_report.py` on the standard sentence with a fixed voice;
    pipeline changes must pass the byte-identical replay regression where
    one exists (see HANDOFF).
- Commits: small steps, message `AVA-<n>: <what>` (repo style).
- Frontend changes only serve after an image rebuild:
  `docker compose build frontend && docker compose up -d frontend`.

### 5 · Verify (gate — no PR without it)

- Walk the AC one by one; each item demonstrably met.
- Run the area's gates; capture the evidence (command output, A/B numbers).
- User-visible changes: verify live on the running stack.
- Visual-quality judgment calls are **not** yours — flag them in the PR
  for the user.

### 6 · Ship

- Push the branch, then `gh pr create --base main --reviewer mattma1970`:
  - Title: `AVA-<n>: <short what>`
  - Body: **What/Why** (2–4 lines) → **AC checklist** (each ✓ with inline
    evidence) → **Verification** → **Follow-ups filed** (issue links).
- Linear: attach the PR URL to the issue, post a short summary comment
  with the PR link, state → **In Review**.

### 7 · After review

- Feedback → new commits on the same branch → re-verify → re-summarize.
- Merged (the user merges, or instructs): state → **Done**, delete the
  branch, `git switch main && git pull`.

### Blocked / partial

- Blocked or AC unclear → comment the question on the issue *now* and
  surface it in chat; do not park it silently.
- Can't finish in this session → push the branch, open a **draft** PR,
  comment the remaining steps on the issue, keep the state **In Progress**.
  Linear holds the state — nothing is lost between sessions.

## Linear hygiene

- Every issue meets the **autonomous-implementable bar**: goal, context,
  acceptance criteria (observable, binary, verification named), and a
  verification plan. When creating or refining issues — planning sessions,
  mid-ticket follow-ups, project breakdowns — load the `linear-issue`
  skill (`@linear-issue`) and follow it.
- States: `Backlog → Todo → In Progress → In Review → Done`
  (`Canceled` / `Duplicate` terminal). Keep the issue's state true at
  every step.
- Labels: `frontend` / `backend` / `nim` / `judgment`. `judgment` = needs
  the user's eyes — those tickets get *prepared*, never closed, by you.
- Projects = finishable stages; ongoing threads = labeled backlog issues.
  A new capability worth 3+ issues deserves a new project — propose it,
  don't stuff an existing one.
- Comment on issues at: unblocks, PRs, completions — not every commit.
- Never move to `Done` what the AC doesn't support.

## Hard stops (always hand to the user)

- Anything labeled `judgment`.
- Credentials, API keys, NGC secrets — never in code, logs, or PRs.
- NIM restarts or serving-state changes the dump baselines depend on —
  coordinate with judging sessions first.

## Quick reference

- Stack: `docker compose ps` · UI `http://localhost:8080` · API
  `http://localhost:8000/health` · LLM debug `127.0.0.1:8001`.
- Face A/B: `backend/scripts/dump_utterance.py --reuse <baseline>` →
  `scripts/face_report.py` · dumps land in `./dumps`.
- Tracking: Linear team `AVA`; the pinned team doc holds the ground rules.
