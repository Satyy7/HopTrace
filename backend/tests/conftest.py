import copy
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import httpx2
import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from app.data.download import CORPUS_FILE, QUERIES_FILE

_ISOLATED_ENV = (
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "LANGSMITH_API_KEY",
    "HOPTRACE_MODELS_DIR",
    "HOPTRACE_QDRANT_URL",
    "HOPTRACE_LANGSMITH_PROJECT",
    "HOPTRACE_CONCURRENCY",
    "HOPTRACE_CAP_APPROVALS",
    "LANGSMITH_TRACING",
    "HOPTRACE_DATA_DIR",
    "HOPTRACE_RUNS_DIR",
    "HOPTRACE_ALLOW_TEST_SPLIT",
)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's real shell environment out of every test."""
    for name in _ISOLATED_ENV:
        monkeypatch.delenv(name, raising=False)


def article(n: int, body: str) -> dict[str, Any]:
    return {
        "title": f"Title {n}",
        "author": None if n == 2 else f"Author {n}",
        "source": f"Source {n}",
        "category": "technology",
        "published_at": f"2023-10-0{n}T12:00:00+00:00",
        "url": f"https://example.com/{n}",
        "body": body,
    }


def evidence(art: dict[str, Any], fact: str) -> dict[str, Any]:
    return {k: art[k] for k in ("title", "author", "source", "category", "published_at", "url")} | {
        "fact": fact
    }


ART1 = article(1, "Alpha reported record profits. Beta was sued. Beta was sued.")
ART2 = article(2, "Gamma launched a phone. Alpha hired a new CEO.")


def toy_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Two articles and one query of each type; ``Beta was sued.`` occurs twice in ART1."""
    queries = [
        {
            "query": "Which company had record profits and hired a CEO?",
            "answer": "Alpha",
            "question_type": "inference_query",
            "evidence_list": [
                evidence(ART1, "Alpha reported record profits."),
                evidence(ART2, "Alpha hired a new CEO."),
            ],
        },
        {
            "query": "Do both sources discuss companies?",
            "answer": "Yes",
            "question_type": "comparison_query",
            "evidence_list": [
                evidence(ART1, "Beta was sued."),
                evidence(ART2, "Gamma launched a phone."),
            ],
        },
        {
            "query": "Was the lawsuit reported before the launch?",
            "answer": "no",
            "question_type": "temporal_query",
            "evidence_list": [
                evidence(ART1, "Alpha reported record profits."),
                evidence(ART2, "Gamma launched a phone."),
                evidence(ART2, "Alpha hired a new CEO."),
            ],
        },
        {
            "query": "What colour is Delta's logo?",
            "answer": "Insufficient information.",
            "question_type": "null_query",
            "evidence_list": [],
        },
    ]
    return [ART1, ART2], queries


def write_raw(raw_dir: Path, articles: list[dict[str, Any]], queries: list[dict[str, Any]]) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / CORPUS_FILE).write_text(json.dumps(articles), encoding="utf-8")
    (raw_dir / QUERIES_FILE).write_text(json.dumps(queries), encoding="utf-8")
    return raw_dir


Mutator = Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]


@pytest.fixture
def make_raw(tmp_path: Path) -> Callable[[Mutator | None], Path]:
    """Write a (optionally mutated) copy of the toy dataset; return its raw directory."""

    def make(mutate: Mutator | None = None) -> Path:
        articles, queries = copy.deepcopy(toy_records())
        if mutate is not None:
            mutate(articles, queries)
        return write_raw(tmp_path / "raw" / "multihop-rag", articles, queries)

    return make


@pytest.fixture
def toy_raw(make_raw: Callable[[Mutator | None], Path]) -> Path:
    return make_raw(None)


def write_tokenizer(folder: Path) -> Path:
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    path = folder / "tokenizer.json"
    tokenizer.save(str(path))
    return path


@pytest.fixture
def word_tokenizer_file(tmp_path: Path) -> Path:
    """A tiny tokenizer.json with one token per word or punctuation mark."""
    return write_tokenizer(tmp_path)


@pytest.fixture(scope="module")
def toy_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder shared by one test module: the toy dataset in ``data/`` and a tokenizer."""
    root = tmp_path_factory.mktemp("toy")
    write_raw(root / "data" / "raw" / "multihop-rag", *toy_records())
    write_tokenizer(root)
    return root


class HashEmbedder:
    """Deterministic unit vectors seeded by each text's SHA-256: equal texts, equal vectors."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.calls = 0

    def _vector(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
        vector = np.random.default_rng(seed).normal(size=self.dim)
        return (vector / np.linalg.norm(vector)).astype(np.float32)

    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        self.calls += 1
        return np.stack([self._vector(t) for t in texts])

    def embed_queries(self, queries: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return self.embed_documents(queries)


class FakeQdrant:
    """In-memory stand-in for the four Qdrant REST endpoints the store uses."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.requests: list[tuple[str, str, Any]] = []

    @staticmethod
    def _ok(result: Any, status: int = 200) -> httpx2.Response:
        return httpx2.Response(status, json={"result": result, "status": "ok"})

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        _, name, *rest = request.url.path.strip("/").split("/")
        collection = self.collections.get(name)
        if not rest and request.method == "PUT":
            vectors = body["vectors"]
            self.collections[name] = {**vectors, "points": {}}
            return self._ok(True)
        if collection is None:
            return httpx2.Response(404, json={"status": {"error": f"Not found: {name}"}})
        if not rest:
            params = {"size": collection["size"], "distance": collection["distance"]}
            return self._ok({"config": {"params": {"vectors": params}}})
        if rest == ["points"]:
            for point in body["points"]:
                collection["points"][point["id"]] = (point["vector"], point["payload"])
            return self._ok({"status": "completed"})
        if rest == ["points", "count"]:
            return self._ok({"count": len(collection["points"])})
        query = np.asarray(body["query"])
        points = collection["points"].items()
        for condition in body.get("filter", {}).get("must", []):
            allowed = set(condition["match"]["any"])
            points = [(i, (v, p)) for i, (v, p) in points if p[condition["key"]] in allowed]
        scored = sorted(
            ((float(np.dot(query, v)), i, p) for i, (v, p) in points),
            key=lambda x: (-x[0], x[1]),
        )[: body["limit"]]
        return self._ok({"points": [{"id": i, "score": s, "payload": p} for s, i, p in scored]})


@pytest.fixture
def fake_qdrant() -> FakeQdrant:
    return FakeQdrant()


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder()


class FakeOpenRouterAPI:
    """Stands in for OpenRouter's chat, embeddings and rerank endpoints behind a ``Gateway``.

    Chat always replies with two search queries (one per line). Vectors come from
    ``HashEmbedder`` at the API embedder's dimension. The reranker scores shorter documents
    higher (ties by position), so its order is easy to predict. Every
    request body is recorded in ``sent``.
    """

    def __init__(self, tmp_path: Path) -> None:
        from app.retrieval.remote import QWEN3_DIM

        self.sent: list[dict[str, Any]] = []
        self._vectors = HashEmbedder(QWEN3_DIM)
        self._tmp = tmp_path

    def _reply(self, request: httpx2.Request) -> httpx2.Response:
        from app.gateway.models import EMBEDDER

        body = json.loads(request.content)
        self.sent.append(body)
        if request.url.path.endswith("/chat/completions"):
            reply = "Wired on the first report\nFortune on the second report"
            return httpx2.Response(
                200,
                json={
                    "id": f"gen-{len(self.sent)}",
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "provider": "Alibaba",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10, "cost": 3e-6},
                },
            )
        if request.url.path.endswith("/rerank"):
            results = [
                {"index": i, "relevance_score": 1.0 / (1 + len(d))}
                for i, d in enumerate(body["documents"])
            ]
            usage = {"total_tokens": 10 * len(results), "cost": 1e-7}
            provider = "Cohere" if body["provider"]["only"] == ["cohere"] else "VoyageAI"
            return httpx2.Response(
                200, json={"results": results, "usage": usage, "provider": provider}
            )
        vectors = self._vectors.embed_documents(body["input"])
        data = [
            {"object": "embedding", "index": i, "embedding": v.tolist()}
            for i, v in enumerate(vectors)
        ]
        usage = {"prompt_tokens": 10 * len(data), "total_tokens": 10 * len(data), "cost": 1e-7}
        return httpx2.Response(
            200,
            json={"object": "list", "data": data, "model": EMBEDDER.model, "provider": "Nebius"}
            | {"usage": usage},
        )

    def vectors_for(self, texts: Sequence[str]) -> np.ndarray:
        """The vectors this fake returns for ``texts``."""
        return self._vectors.embed_documents(texts)

    def gateway(self, *args: Any, price: float = 1e-8, **kwargs: Any) -> Any:
        """A gateway over this fake; signature-compatible with ``build_gateway``.

        ``price`` is the per-token input price of the embedder and the rerankers.
        """
        from openai import AsyncOpenAI

        from app.gateway.budget import BudgetGuard
        from app.gateway.cache import ResponseCache
        from app.gateway.client import Gateway
        from app.gateway.ledger import Ledger
        from app.gateway.models import EMBEDDER, GENERATOR, RERANKERS
        from app.gateway.pricing import Price, PriceSnapshot

        client = AsyncOpenAI(
            api_key="test",
            base_url="https://openrouter.test/api/v1",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._reply)),
        )
        return Gateway(
            client=client,
            cache=ResponseCache(self._tmp / "cache.sqlite"),
            ledger=Ledger(self._tmp / "ledger.sqlite"),
            guard=BudgetGuard(),
            prices=PriceSnapshot(
                "t",
                {m: Price(price, 0.0, 0.0, "x") for m in (EMBEDDER.model, *RERANKERS)}
                | {GENERATOR.model: Price(3e-8, 1.3e-7, 0.0, "alibaba")},
            ),
            run_id=kwargs.get("run_id"),
            replay=kwargs.get("replay", False),
            daily_limit_usd=kwargs.get("daily_limit_usd"),
        )


@pytest.fixture
def openrouter_api(tmp_path: Path) -> FakeOpenRouterAPI:
    return FakeOpenRouterAPI(tmp_path)
