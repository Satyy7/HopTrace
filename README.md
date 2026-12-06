# HopTrace

Evaluation-driven agentic RAG for multi-hop question answering on MultiHop-RAG.

The product is measured, reproducible improvement. Every optimization starts from a
diagnosed failure category, and is reported with confidence intervals, cost and latency,
whether it helped or not.

**Status:** in development; no results yet. Every number this README shows will come from
a run artifact with a `run_id`.

## Setup (Windows, PowerShell)

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/), Docker Desktop.

```powershell
Copy-Item .env.example .env   # then fill in the keys
docker compose up -d          # Qdrant on 127.0.0.1:6333
uv sync
uv run hoptrace doctor        # checks Python, local models, Qdrant, API keys
uv run pytest
uv run ruff check . ; uv run ruff format --check .
```

Behind a TLS-inspecting proxy, `pyproject.toml` already tells uv to use the Windows
certificate store.

Results, with confidence intervals, cost and run IDs, will be published in `docs/RESULTS.md`.
