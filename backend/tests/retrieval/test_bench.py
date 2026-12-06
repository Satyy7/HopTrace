import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.retrieval.bench import make_texts, run_benchmark, write_artifact


def _words(text: str) -> int:
    return len(text.split())


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        self.calls += 1
        return np.zeros((len(texts), 4))

    def token_counts(self, texts: Sequence[str]) -> list[int]:
        return [_words(t) for t in texts]


class FakeReranker:
    def __init__(self) -> None:
        self.calls = 0

    def score(self, query: str, documents: Sequence[str], batch_size: int = 32) -> list[float]:
        self.calls += 1
        return [0.0] * len(documents)


def test_make_texts_is_deterministic_distinct_and_near_target() -> None:
    texts = make_texts(20, 100, _words)
    assert texts == make_texts(20, 100, _words)
    assert len(set(texts)) == 20
    assert all(95 <= _words(t) <= 105 for t in texts)


def test_run_benchmark_warms_up_then_repeats() -> None:
    embedder, reranker = FakeEmbedder(), FakeReranker()
    results = run_benchmark(
        embedder, reranker, n_chunks=10, chunk_tokens=(50, 100), n_pairs=4, repeats=2
    )
    assert [r["target_tokens"] for r in results] == [50, 100]
    assert embedder.calls == reranker.calls == 2 * (1 + 2)  # per length: warm-up + repeats
    first = results[0]
    assert first["embed"]["chunks"] == 10
    assert first["rerank"]["pairs"] == 4
    rates = first["embed"]
    assert rates["min_per_sec"] <= rates["median_per_sec"] <= rates["max_per_sec"]


def test_write_artifact_records_run_id_and_environment(tmp_path: Path) -> None:
    run_id, path = write_artifact([{"target_tokens": 1}], tmp_path, {"threads": None})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent == tmp_path / "bench"
    assert data["run_id"] == run_id
    assert run_id.startswith("bench-local-")
    assert data["machine"]["logical_cpus"] > 0
    assert set(data["versions"]) == {"fastembed", "onnxruntime", "numpy"}
    assert data["settings"] == {"threads": None}
    assert data["results"] == [{"target_tokens": 1}]
