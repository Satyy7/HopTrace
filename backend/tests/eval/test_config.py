from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import REPO_ROOT
from app.eval.config import (
    BM25,
    Agent,
    Correction,
    DenseRetrieval,
    Generation,
    Hybrid,
    NoRetrieval,
    OracleRetrieval,
    RandomRetrieval,
    Rerank,
    RunConfig,
    load_config,
)

BASE = 'name = "x"\nchunkset = "chunks-0123456789ab"\n'


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_loads_typed_retrieval(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, BASE + '[retrieval]\nkind = "random"\nseed = 3\n'))
    assert config.retrieval == RandomRetrieval(kind="random", seed=3)
    assert config.retrieval_depth == 50


def test_hash_ignores_layout_but_not_values(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, BASE + '[retrieval]\nkind = "oracle"\n'))
    b = load_config(
        _write(
            tmp_path,
            'chunkset = "chunks-0123456789ab"\nname = "x"\nretrieval = {kind = "oracle"}\n',
        )
    )
    assert a.sha256() == b.sha256()
    assert a.model_copy(update={"retrieval_depth": 10}).sha256() != a.sha256()
    assert isinstance(a.retrieval, OracleRetrieval)


@pytest.mark.parametrize(
    "text",
    [
        BASE + '[retrieval]\nkind = "oracle"\ntypo = 1\n',  # unknown key
        BASE + '[retrieval]\nkind = "sparse"\n',  # unknown kind
        BASE + '[retrieval]\nkind = "dense"\n[retrieval.hybrid]\nbm25_weight = 0\n',
        'name = "Bad Name"\nchunkset = "chunks-0123456789ab"\n[retrieval]\nkind = "oracle"\n',
        BASE + 'retrieval_depth = 0\n[retrieval]\nkind = "oracle"\n',
    ],
)
def test_invalid_configs_are_rejected(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, text))


CLOSED_BOOK = '[retrieval]\nkind = "none"\n[generation]\nprompt = "closed-book-v1"\n'
ORACLE = BASE + 'retrieval_depth = 10\n[retrieval]\nkind = "oracle"\n[generation]\n'


def test_closed_book_config(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, BASE + CLOSED_BOOK))
    assert isinstance(config.retrieval, NoRetrieval)
    assert config.generation == Generation(prompt="closed-book-v1", max_tokens=64)
    assert config.canonical()["generation"] == {"prompt": "closed-book-v1", "max_tokens": 64}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (BASE + '[retrieval]\nkind = "none"\n', "needs a \\[generation\\] section"),
        (ORACLE + 'prompt = "closed-book-v1"\ncontext_k = 5\n', "does not fit retrieval"),
        (BASE + '[retrieval]\nkind = "none"\n[generation]\nprompt = "rag-v1"\n', "does not fit"),
        (ORACLE + 'prompt = "rag-v1"\n', "context_k is required"),
        (BASE + CLOSED_BOOK + "context_k = 5\n", "context_k is required with retrieval"),
        (ORACLE + 'prompt = "rag-v1"\ncontext_k = 60\n', "less than or equal to 50"),
        (
            BASE + 'retrieval_depth = 5\n[retrieval]\nkind = "oracle"\n'
            '[generation]\nprompt = "rag-v1"\ncontext_k = 10\n',
            "cannot exceed retrieval_depth",
        ),
        (BASE + CLOSED_BOOK.replace("closed-book-v1", "v0"), "unknown prompt"),
        (BASE + CLOSED_BOOK + "max_tokens = 0\n", "greater than or equal to 1"),
    ],
)
def test_invalid_generation_configs(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        load_config(_write(tmp_path, text))


ORACLE_RAG = BASE + '[retrieval]\nkind = "oracle"\n[generation]\nprompt = "rag-v1"\n'


def test_rag_config(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, ORACLE_RAG + "context_k = 10\n"))
    assert config.generation == Generation(prompt="rag-v1", max_tokens=64, context_k=10)
    closed = load_config(_write(tmp_path, BASE + CLOSED_BOOK))
    assert "context_k" not in closed.canonical()["generation"]  # closed-book hash unchanged


def test_optional_sections_do_not_change_existing_hashes() -> None:
    # Hashes recorded in earlier run manifests must stay valid when the schema grows.
    oracle = load_config(REPO_ROOT / "configs" / "oracle.toml")
    assert "generation" not in oracle.canonical()
    assert oracle.sha256().startswith("b7f0682abfa0")
    dense = load_config(REPO_ROOT / "configs" / "dense-bge.toml")
    assert "outlets" not in dense.canonical()["retrieval"]
    assert dense.sha256().startswith("ea7de21d147d")


def test_committed_configs_parse() -> None:
    for path in sorted((REPO_ROOT / "configs").glob("*.toml")):
        assert load_config(path).name == path.stem


def test_date_quota_needs_the_outlet_quota_not_the_filter() -> None:
    assert DenseRetrieval(kind="dense", outlets="quota", dates="quota").dates == "quota"
    assert DenseRetrieval(kind="dense", dates="quota").outlets is None
    with pytest.raises(ValidationError, match="use it with outlets = 'quota'"):
        DenseRetrieval(kind="dense", outlets="filter", dates="quota")


def test_rerank_section_is_checked_against_retrieval() -> None:
    base = {"name": "x", "chunkset": "chunks-0123456789ab", "retrieval_depth": 20}
    rerank = Rerank(model="mongodb/rerank-2.5")
    assert rerank.depth == 30
    ok = RunConfig(
        **base,
        retrieval=OracleRetrieval(kind="oracle"),
        rerank=rerank.model_copy(update={"depth": 20}),
    )
    assert ok.canonical()["rerank"] == {"model": "mongodb/rerank-2.5", "depth": 20}
    with pytest.raises(ValidationError, match="rerank depth cannot exceed retrieval_depth"):
        RunConfig(**base, retrieval=OracleRetrieval(kind="oracle"), rerank=rerank)
    with pytest.raises(ValidationError, match="needs retrieval to rerank"):
        RunConfig(
            **base,
            retrieval=NoRetrieval(kind="none"),
            rerank=rerank,
            generation=Generation(prompt="closed-book-v1"),
        )
    with pytest.raises(ValidationError):
        Rerank(model="qwen/qwen3-reranker-8b")


def test_bm25_and_hybrid_sections(tmp_path: Path) -> None:
    lexical = load_config(_write(tmp_path, BASE + '[retrieval]\nkind = "bm25"\n'))
    assert lexical.canonical()["retrieval"] == {"kind": "bm25", "bm25": {"k1": 1.2, "b": 0.75}}
    hybrid = load_config(
        _write(
            tmp_path,
            BASE + '[retrieval]\nkind = "dense"\n[retrieval.hybrid]\nbm25_weight = 0.25\n',
        )
    )
    assert hybrid.retrieval == DenseRetrieval(kind="dense", hybrid=Hybrid(bm25_weight=0.25))
    assert hybrid.canonical()["retrieval"]["hybrid"] == {
        "bm25": {"k1": 1.2, "b": 0.75},
        "rrf_k": 60,
        "bm25_weight": 0.25,
    }
    with pytest.raises(ValidationError):
        Hybrid(bm25=BM25(b=1.5))


def test_headers_and_article_cap_are_optional_retrieval_fields() -> None:
    plain = DenseRetrieval(kind="dense")
    assert "headers" not in plain.model_dump(exclude_none=True)
    assert "max_per_article" not in plain.model_dump(exclude_none=True)
    tuned = DenseRetrieval(kind="dense", headers="outlet-day-title", max_per_article=2)
    assert tuned.model_dump(exclude_none=True)["headers"] == "outlet-day-title"
    with pytest.raises(ValidationError):
        DenseRetrieval(kind="dense", max_per_article=0)
    with pytest.raises(ValidationError):
        DenseRetrieval(kind="dense", headers="title-only")


def test_agent_section_needs_the_api_embedder_and_no_reranker() -> None:
    base = {"name": "x", "chunkset": "chunks-0123456789ab"}
    qwen3 = DenseRetrieval(kind="dense", embedder="qwen3-embedding-8b")
    config = RunConfig(**base, retrieval=qwen3, agent=Agent())
    assert config.canonical()["agent"] == {
        "decompose_prompt": "decompose-v1",
        "max_claims": 4,
        "max_tokens": 160,
        "include_question": True,
    }
    led = RunConfig(**base, retrieval=qwen3, agent=Agent(question_lead=6))
    assert led.canonical()["agent"]["question_lead"] == 6
    with pytest.raises(ValidationError, match="question_lead needs include_question"):
        Agent(question_lead=6, include_question=False)
    with pytest.raises(ValidationError, match="embedder = 'qwen3-embedding-8b'"):
        RunConfig(**base, retrieval=DenseRetrieval(kind="dense"), agent=Agent())
    with pytest.raises(ValidationError, match="cannot be combined"):
        RunConfig(
            **base,
            retrieval=qwen3,
            agent=Agent(),
            rerank=Rerank(model="cohere/rerank-5-fast", depth=20),
        )
    with pytest.raises(ValidationError, match="unknown prompt"):
        Agent(decompose_prompt="rag-v1")


def test_agent_correction_needs_generation() -> None:
    base = {"name": "x", "chunkset": "chunks-0123456789ab"}
    qwen3 = DenseRetrieval(kind="dense", embedder="qwen3-embedding-8b")
    agent = Agent(correction=Correction())
    with pytest.raises(ValidationError, match=r"add a \[generation\] section"):
        RunConfig(**base, retrieval=qwen3, agent=agent)
    generation = Generation(prompt="rag-v1", context_k=10)
    config = RunConfig(**base, retrieval=qwen3, agent=agent, generation=generation)
    assert config.canonical()["agent"]["correction"] == {
        "check_prompt": "check-v1",
        "max_rounds": 2,
        "per_query": 2,
        "max_tokens": 96,
    }
    with pytest.raises(ValidationError, match="unknown prompt"):
        Correction(check_prompt="decompose-v2")
    with pytest.raises(ValidationError):
        Correction(max_rounds=4)
