"""Read-only access to stored results, for the API.

A finished run never changes, so what is computed from one is kept in memory. Runs on the
test split are refused here, whatever the environment allows elsewhere.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any

from app.config import Settings
from app.data.chunking import Chunk, doc_id_of
from app.data.chunkset import load_chunks
from app.data.gold import GoldFact, occurrences
from app.data.multihop import Article, Query
from app.data.splits import LockedSplitError, Split, dev_halves
from app.eval.compare import HEADLINE, IncomparableRunsError, compare_runs, find_run, load_run
from app.eval.failures import diagnose_run
from app.eval.runner import aggregate, load_run_inputs
from app.eval.summary import run_summaries


class QueryNotFoundError(LookupError):
    """The run has no such question."""


def refuse_test_split(split: str) -> None:
    """Raise if ``split`` is the test split, which the API never serves."""
    if split == Split.TEST:
        raise LockedSplitError("the test split is not served")


@dataclass(frozen=True)
class RunCorpus:
    """What a run's rows refer to: questions, gold facts, chunks and articles."""

    queries: Mapping[str, Query]
    gold: Mapping[str, Sequence[GoldFact]]
    chunks: Mapping[str, Chunk]
    articles: Mapping[str, Article]


def segments(chunk: Chunk, body: str, facts: Mapping[int, str]) -> list[dict[str, Any]]:
    """Cut a chunk's text where gold facts start or end, naming the facts in each piece."""
    spans = [
        (index, max(at, chunk.start) - chunk.start, min(at + len(fact), chunk.end) - chunk.start)
        for index, fact in facts.items()
        for at in occurrences(body, fact)
        if at < chunk.end and at + len(fact) > chunk.start
    ]
    cuts = sorted({0, len(chunk.text), *(c for _, start, end in spans for c in (start, end))})
    return [
        {
            "text": chunk.text[low:high],
            "facts": sorted({i for i, start, end in spans if start <= low and high <= end}),
        }
        for low, high in pairwise(cuts)
    ]


class Catalog:
    """Stored runs and what can be computed from them without any API call."""

    def __init__(self, settings: Settings) -> None:
        """Read from the runs and data folders of ``settings``; nothing is loaded yet."""
        self._runs_dir, self._data_dir = settings.runs_dir, settings.data_dir
        self._run = lru_cache(maxsize=8)(load_run)
        self._corpus = lru_cache(maxsize=4)(self._load_corpus)
        self._summaries = lru_cache(maxsize=1)(self._load_summaries)
        self._metrics = lru_cache(maxsize=256)(lambda path: aggregate(self._run(path)[1]))
        self._failures = lru_cache(maxsize=32)(
            lambda path: diagnose_run(path, self._data_dir, allow_test=False)
        )
        self._compare = lru_cache(maxsize=64)(self._load_compare)
        self._halves = lru_cache(maxsize=1)(lambda: dev_halves(self._data_dir))

    def _path(self, run_id: str) -> Path:
        path = find_run(self._runs_dir, run_id)
        refuse_test_split(json.loads((path / "manifest.json").read_text("utf-8"))["split"])
        return path

    def _load_summaries(self, _: frozenset[str]) -> list[dict[str, Any]]:
        return run_summaries(self._runs_dir)

    def _load_corpus(self, chunkset: str, split: Split) -> RunCorpus:
        inputs, set_dir = load_run_inputs(self._data_dir, chunkset, split, allow_test=False)
        return RunCorpus(
            {q.qid: q for q in inputs.queries},
            inputs.gold,
            {c.chunk_id: c for c in load_chunks(set_dir)},
            inputs.articles,
        )

    def _load_compare(self, a: Path, b: Path, half: str | None) -> dict[str, Any]:
        qids = set(self._halves()[half]) if half else None
        result = compare_runs(a, b, half=half, qids=qids)
        if not result["queries"]:
            raise IncomparableRunsError(f"the runs have no queries in the {half} half of dev")
        return result

    def _corpus_of(self, manifest: dict[str, Any]) -> RunCorpus:
        return self._corpus(manifest["chunkset"], Split(manifest["split"]))

    def summaries(self) -> list[dict[str, Any]]:
        """Every run in start order; recomputed only when a run was added or removed."""
        folders = (self._runs_dir / "eval").glob("*/manifest.json")
        return self._summaries(frozenset(path.parent.name for path in folders))

    def run(self, run_id: str) -> dict[str, Any]:
        """One run's summary, manifest and metrics."""
        path = self._path(run_id)
        manifest, _ = self._run(path)
        metrics = self._metrics(path)
        if manifest.get("cost_basis"):  # replayed from the cache: the timings mean nothing
            metrics = {**metrics, "latency_ms": None}
        summary = next(s for s in self.summaries() if s["run_id"] == run_id)
        return {"summary": summary, "manifest": manifest, "metrics": metrics}

    def failures(self, run_id: str) -> dict[str, Any]:
        """Why a run's wrong answers are wrong: the distribution, and one cause per question."""
        return self._failures(self._path(run_id))

    def compare(self, a: str, b: str, half: str | None) -> dict[str, Any]:
        """Run ``b`` against run ``a`` on the same questions, or on one half of dev."""
        return self._compare(self._path(a), self._path(b), half)

    def _query_row(
        self, row: dict[str, Any], query: Query, manifest: dict[str, Any]
    ) -> dict[str, Any]:
        score = row["answer_score"] or {}
        retrieval = row["retrieval"]
        return {
            "qid": row["qid"],
            "question": query.query,
            "question_type": row["question_type"],
            "gold_answer": query.answer,
            "answer": row["answer"],
            "verdict": score.get("verdict"),
            "decided_by": score.get("decided_by"),
            "reason": score.get("reason"),
            "evidence_complete": retrieval and retrieval[HEADLINE] == 1.0,
            "route": row.get("route"),
            "cost_usd": row["cost_usd"],
            "latency_ms": None if manifest.get("cost_basis") else row["latency_ms"],
            "error": row["error"],
        }

    def queries(
        self,
        run_id: str,
        *,
        question_type: str | None,
        verdict: str | None,
        offset: int,
        limit: int,
    ) -> dict[str, Any]:
        """Return a page of a run's questions, optionally of one type or with one verdict."""
        manifest, rows = self._run(self._path(run_id))
        corpus = self._corpus_of(manifest)
        found = [
            row
            for row in rows
            if question_type in (None, row["question_type"])
            and verdict in (None, (row["answer_score"] or {}).get("verdict"))
        ]
        page = found[offset : offset + limit]
        items = [self._query_row(r, corpus.queries[r["qid"]], manifest) for r in page]
        return {"total": len(found), "offset": offset, "limit": limit, "items": items}

    def query(self, run_id: str, qid: str) -> dict[str, Any]:
        """One question of a run: its gold facts and the retrieved text with them marked."""
        manifest, rows = self._run(self._path(run_id))
        row = next((r for r in rows if r["qid"] == qid), None)
        if row is None:
            raise QueryNotFoundError(f"{run_id} has no question {qid}")
        corpus = self._corpus_of(manifest)
        query, gold = corpus.queries[qid], corpus.gold.get(qid, [])
        ranking = row["retrieved"] or []
        context_k = (manifest.get("generation") or {}).get("context_k") or 0
        facts = []
        for fact in gold:
            evidence = query.evidence_list[fact.fact_index]
            ranks = (r for r, cid in enumerate(ranking, start=1) if cid in fact.chunk_ids)
            facts.append(
                {
                    "index": fact.fact_index,
                    "text": evidence.fact,
                    "source": evidence.source,
                    "title": evidence.title,
                    "published_at": evidence.published_at.isoformat(),
                    "url": evidence.url,
                    "rank": next(ranks, None),
                }
            )
        chunks = []
        for rank, chunk_id in enumerate(ranking, start=1):
            doc_id = doc_id_of(chunk_id)
            article, chunk = corpus.articles[doc_id], corpus.chunks[chunk_id]
            texts = {
                f.fact_index: query.evidence_list[f.fact_index].fact
                for f in gold
                if f.doc_id == doc_id
            }
            chunks.append(
                {
                    "rank": rank,
                    "chunk_id": chunk_id,
                    "source": article.source,
                    "title": article.title,
                    "published_at": article.published_at.isoformat(),
                    "in_prompt": rank <= context_k,
                    "gold_facts": [f.fact_index for f in gold if chunk_id in f.chunk_ids],
                    "segments": segments(chunk, article.body, texts),
                }
            )
        return {
            "run_id": run_id,
            "query": self._query_row(row, query, manifest),
            "facts": facts,
            "chunks": chunks,
            "details": row.get("details") or {},
        }

    def artifacts(self, kind: str) -> list[dict[str, Any]]:
        """Artifacts in ``runs/<kind>``, newest first, without any on the test split."""
        paths = (self._runs_dir / kind).glob("*.json")
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
        served = [
            p
            for p in payloads
            if all(entry.get("split") != Split.TEST for entry in (p, *p.get("tests", [])))
        ]
        return sorted(served, key=lambda p: (p["timestamp"], p["run_id"]), reverse=True)
