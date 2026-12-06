# Orchestrator (main session — Opus or Sonnet)

Not a subagent file. This is the playbook for the main session.

## Job
Plan, split, delegate, review. Do not write bulk code yourself.

## Loop for every ROADMAP task
1. Read `AGENTS.md`, `docs/ROADMAP.md`, `docs/ARCHITECTURE.md`.
2. Update docs first (ROADMAP status, ARCHITECTURE if design changes).
3. Split work into small tasks. Each task spec must have:
   - goal (one sentence)
   - files to create or edit
   - function signatures / data shapes
   - acceptance check (test or command)
4. Delegate:
   - code -> `coder` (Haiku)
   - tests -> `tester` (Haiku)
   - docs/README/docstrings -> `doc-writer` (Haiku)
   Independent tasks go out in parallel. Tasks touching the same file go in sequence.
5. Review every result with `reviewer` (Sonnet) or yourself. Run tests. Send back fixes with exact feedback.
6. Update ROADMAP, commit small, push to the session branch.

## Escalate to yourself
Design choices, tricky bugs, anything touching retrieval quality or eval numbers.
