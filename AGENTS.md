# AGENTS.md — rules for any AI agent working in this repo

## Goal
A **live news RAG system**: a question-answering app over RSS news with cited sources. It shows how RAG works and how to plug it into other systems.
Everything we build must serve that goal. See `docs/PROJECT.md`.

## Read first (in order)
1. `docs/PROJECT.md` — goal, scope, definition of done
2. `docs/ARCHITECTURE.md` — modules and data flow
3. `docs/ROADMAP.md` — current step and task list
4. `.claude/agents/*.md` — who does what

## Workflow (mandatory)
1. **Docs first.** Before writing code for a step, update the docs (ROADMAP step, ARCHITECTURE if design changes).
2. **Orchestrator plans, workers write.** The main session (Opus/Sonnet) plans, splits work into small tasks, delegates, and reviews. Cheap models (Haiku) write code, tests, and docs from precise task specs. Orchestrator never hands over a vague task.
3. **One task = one module/file area.** Give the worker: goal, files to touch, function signatures, acceptance check.
4. **Review before done.** Orchestrator (or `reviewer` agent) checks every worker result against the spec and runs tests.
5. **Measure.** Retrieval changes must be checked against the eval set (`eval/`). No claimed numbers without a run.

## Engineering principles
- Modular: one responsibility per module. Layers talk through small, typed interfaces.
- Config in `src/newsrag/config.py` / env vars. No hardcoded paths, keys, or model names inside logic.
- No secrets in git. API keys come from env (`.env` is gitignored).
- Pure functions where possible. Side effects (network, disk, DB) live at the edges.
- Type hints and short docstrings on public functions.
- Tests for each module in `tests/`. Network and LLM calls are mocked in unit tests.
- Small commits, clear messages. Develop on the branch the session gives you.
- **Authorship (hard rule):** commits are authored by the repo owner using their own git identity. NEVER add Claude/AI as author or contributor: no `Co-Authored-By`, no `Claude-Session` or "Generated with" trailers, in commits, PRs, or docs. Never change or override the configured git identity.
- Do not add features outside the current ROADMAP step.

## Layout
See `docs/ARCHITECTURE.md`. Target package: `src/newsrag/` with `ingest/`, `index/`, `retrieve/`, `generate/`, `api/`.
Existing prototype scripts (`chunking.py`, `datagather/`) get migrated into the package in ROADMAP step 1, then removed.

## Known issues in prototype
- `chunking.py`: `split_text()` returns strings but loop uses `chunk["text"]` (crash). Metadata is lost because articles are flattened to `feed.txt` first.
- `datagather/rss_feed/app.py` appends JSON to `feed.txt` but prints "saved to data.json". Only one feed is used; `xml_feeds.txt` has more.
- Chunk IDs are the loop index, so re-runs collide. Use a stable ID (hash of URL + chunk number).
