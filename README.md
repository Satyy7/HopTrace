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
uv run hoptrace data download # MultiHop-RAG at a pinned revision, SHA-256 verified
uv run hoptrace data validate # integrity checks, per-type stats, samples -> runs/data/
uv run hoptrace data chunk    # content-hashed chunk set + chunk-level gold
uv run hoptrace data split    # stratified dev/test/smoke/pilot splits (test is locked)
uv run hoptrace index configs/dense-bge.toml          # embed chunks on CPU -> Qdrant (once)
uv run hoptrace index configs/dense-qwen3.toml --dry-run # API embedder: pre-flight estimate first
uv run hoptrace eval configs/random.toml --split dev   # -> runs/eval/<run_id>/
uv run hoptrace eval configs/closed-book.toml --dry-run # paid configs: pre-flight estimate only
uv run hoptrace eval configs/agent-decompose-hybrid.toml --dry-run # staged: estimates the first uncached stage
uv run hoptrace compare <run_a> <run_b>                # paired diffs, bootstrap CIs, McNemar
uv run hoptrace report --split dev                     # markdown table of every dev run
uv run hoptrace failures <run_id>                      # primary failure cause per query
uv run hoptrace holm configs/families/dev-ablations.toml # Holm-corrected p-values, all claims
uv run hoptrace label --set tune                       # hand-label answers the rules cannot score
uv run hoptrace judge calibrate --labels holdout --dry-run  # judge vs rule verdicts and hand labels (kappa)
uv run hoptrace judge apply RUN_ID --calibration CAL_ID --dry-run  # judged copies of answer runs
uv run pytest
uv run ruff check . ; uv run ruff format --check .
```

Behind a TLS-inspecting proxy, `pyproject.toml` already tells uv to use the Windows
certificate store.

Results, with confidence intervals, cost and run IDs, will be published in `docs/RESULTS.md`.

## Dataset

[MultiHop-RAG]:
609 news articles and 2,556 queries, licensed ODC-BY. The files are fetched from Hugging Face
at a pinned commit and must match a pinned SHA-256. They are not redistributed here.
