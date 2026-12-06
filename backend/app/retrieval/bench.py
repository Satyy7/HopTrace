"""CPU throughput benchmark for the local embedder and reranker; results go to a run artifact."""

import json
import os
import platform
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# News-style filler so token statistics resemble the corpus (2023 news articles).
_PARAGRAPH = (
    "The central bank held interest rates steady on Wednesday, citing cooling inflation and a "
    "resilient labor market, while officials signaled that further tightening remained possible "
    "if price pressures returned. Shares of major technology companies rose after quarterly "
    "earnings beat analyst expectations, driven by strong demand for cloud services and "
    "artificial intelligence chips. Meanwhile, regulators in Brussels opened an investigation "
    "into whether a leading search provider abused its dominant position in online advertising, "
    "and a spokesperson for the company said it would cooperate fully with the inquiry."
)
QUERY = "Which company's earnings beat expectations because of demand for AI chips?"


class Embedder(Protocol):
    """What the benchmark needs from an embedder."""

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed passages."""
        ...

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        """Count tokens per text."""
        ...


class Reranker(Protocol):
    """What the benchmark needs from a reranker."""

    def score(self, query: str, documents: Sequence[str], batch_size: int = 32) -> list[float]:
        """Score documents against a query."""
        ...


def make_texts(n: int, target_tokens: int, count_tokens: Callable[[str], int]) -> list[str]:
    """Build ``n`` distinct, deterministic texts of roughly ``target_tokens`` tokens each."""
    words = _PARAGRAPH.split()
    tokens_per_word = count_tokens(_PARAGRAPH) / len(words)
    n_words = max(1, round(target_tokens / tokens_per_word))
    texts = []
    for i in range(n):
        shift = (i * 7) % len(words)
        rotated = words[shift:] + words[:shift]
        repeated = rotated * (n_words // len(rotated) + 1)
        texts.append(f"[{i}] " + " ".join(repeated[:n_words]))
    return texts


def _timed(fn: Callable[[], object], repeats: int) -> list[float]:
    fn()  # warm-up: first call pays graph optimization and memory allocation
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        durations.append(time.perf_counter() - start)
    return durations


def _rates(count: int, durations: Sequence[float]) -> dict[str, float]:
    rates = [count / d for d in durations]
    return {
        "median_per_sec": statistics.median(rates),
        "min_per_sec": min(rates),
        "max_per_sec": max(rates),
    }


def run_benchmark(
    embedder: Embedder,
    reranker: Reranker,
    *,
    n_chunks: int = 128,
    chunk_tokens: Sequence[int] = (256, 512),
    n_pairs: int = 64,
    repeats: int = 3,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Measure embedding (chunks/sec) and reranking (pairs/sec) at each chunk length."""
    results = []
    for target in chunk_tokens:
        texts = make_texts(n_chunks, target, lambda t: embedder.token_counts([t])[0])
        counts = embedder.token_counts(texts)
        pairs = texts[:n_pairs]
        embed_times = _timed(partial(embedder.embed_documents, texts, batch_size), repeats)
        rerank_times = _timed(partial(reranker.score, QUERY, pairs, batch_size), repeats)
        results.append(
            {
                "target_tokens": target,
                "mean_tokens": statistics.mean(counts),
                "max_tokens": max(counts),
                "embed": {"chunks": len(texts), **_rates(len(texts), embed_times)},
                "rerank": {"pairs": len(pairs), **_rates(len(pairs), rerank_times)},
            }
        )
    return results


def _cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg

        key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    return platform.processor() or "unknown"


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def write_artifact(
    results: list[dict[str, Any]], runs_dir: Path, settings: dict[str, Any]
) -> tuple[str, Path]:
    """Write results plus environment details to ``runs/bench/<run_id>.json``."""
    now = datetime.now(UTC)
    run_id = f"bench-local-{now:%Y%m%dT%H%M%SZ}"
    artifact = {
        "run_id": run_id,
        "timestamp": now.isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "machine": {
            "cpu": _cpu_name(),
            "logical_cpus": os.cpu_count(),
            "os": platform.platform(),
            "python": platform.python_version(),
        },
        "versions": {p: version(p) for p in ("fastembed", "onnxruntime", "numpy")},
        "settings": settings,
        "results": results,
    }
    path = runs_dir / "bench" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return run_id, path
