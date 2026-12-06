"""Build the chunk set (chunks plus gold mapping), named by a hash of everything it depends on.

Layout: ``<root>/<chunkset_id>/{chunks.jsonl, gold.jsonl, manifest.json}``. A chunk set that
already exists is reused and never rewritten. A new one is written to a temporary folder and
renamed into place only when complete.
"""

import hashlib
import json
import shutil
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from app.data.chunking import Chunk, chunk_article
from app.data.gold import COVERAGE_THRESHOLD, GoldFact, gold_for_query
from app.data.multihop import Dataset

# Bump when chunking or gold-mapping code changes in a way that alters output.
CHUNKER_VERSION = 1
SMALL_CHUNK_TOKENS = 32


class GoldMappingError(RuntimeError):
    """Some gold fact has no chunk that covers it; the chunk set would be unusable."""


def chunkset_id(inputs: dict[str, Any]) -> str:
    """Return ``chunks-<hash>`` over the canonical JSON of ``inputs``."""
    canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return "chunks-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def chunk_inputs(
    file_sha256: dict[str, str], tokenizer_sha256: str, max_tokens: int
) -> dict[str, Any]:
    """Everything that determines the chunk set's content."""
    return {
        "dataset_sha256": dict(sorted(file_sha256.items())),
        "tokenizer_sha256": tokenizer_sha256,
        "max_tokens": max_tokens,
        "coverage_threshold": COVERAGE_THRESHOLD,
        "chunker_version": CHUNKER_VERSION,
    }


def _summary(
    chunks: list[Chunk], gold: dict[str, list[GoldFact]], dataset: Dataset
) -> dict[str, Any]:
    tokens = [c.n_tokens for c in chunks]
    per_doc = Counter(c.doc_id for c in chunks)
    facts = [f for fs in gold.values() for f in fs]
    by_id = {c.chunk_id: c for c in chunks}
    contained = 0
    for query in dataset.queries:
        for fact, evidence in zip(gold[query.qid], query.evidence_list, strict=True):
            contained += any(evidence.fact in by_id[cid].text for cid in fact.chunk_ids)
    return {
        "chunks": len(chunks),
        "tokens": {
            "total": sum(tokens),
            "min": min(tokens),
            "median": statistics.median(tokens),
            "max": max(tokens),
        },
        f"chunks_under_{SMALL_CHUNK_TOKENS}_tokens": sum(t < SMALL_CHUNK_TOKENS for t in tokens),
        "chunks_per_doc": {
            "min": min(per_doc.values()),
            "median": statistics.median(per_doc.values()),
            "max": max(per_doc.values()),
        },
        "facts": len(facts),
        "gold_chunks_per_fact": {
            str(k): v for k, v in sorted(Counter(len(f.chunk_ids) for f in facts).items())
        },
        "facts_fully_inside_a_gold_chunk": contained,
    }


def build_chunkset(
    dataset: Dataset, tokenizer: Tokenizer, root: Path, inputs: dict[str, Any]
) -> tuple[str, Path, bool]:
    """Build the chunk set for ``inputs`` unless it exists; return ``(id, path, built)``."""
    set_id = chunkset_id(inputs)
    target = root / set_id
    if (target / "manifest.json").is_file():
        return set_id, target, False

    by_doc = {a.doc_id: chunk_article(a, tokenizer, inputs["max_tokens"]) for a in dataset.articles}
    gold = {q.qid: gold_for_query(q, dataset.article_by_url, by_doc) for q in dataset.queries}
    missing = [(qid, f.fact_index) for qid, fs in gold.items() for f in fs if not f.chunk_ids]
    if missing:
        raise GoldMappingError(f"{len(missing)} fact(s) have no gold chunk, e.g. {missing[:3]}")

    chunks = [c for cs in by_doc.values() for c in cs]
    tmp = root / f".{set_id}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)  # leftovers of an interrupted build of this same set
    tmp.mkdir(parents=True)
    with (tmp / "chunks.jsonl").open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    with (tmp / "gold.jsonl").open("w", encoding="utf-8") as handle:
        for query in dataset.queries:
            row = {
                "qid": query.qid,
                "question_type": str(query.question_type),
                "facts": [asdict(f) for f in gold[query.qid]],
            }
            handle.write(json.dumps(row) + "\n")
    manifest = {"chunkset_id": set_id, "inputs": inputs, "summary": _summary(chunks, gold, dataset)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.rename(target)
    return set_id, target, True


class ChunksetNotFoundError(FileNotFoundError):
    """The requested chunk set has not been built."""


def chunkset_dir(root: Path, set_id: str) -> Path:
    """Return the folder of a built chunk set, or raise with the command that builds it."""
    path = root / set_id
    if not (path / "manifest.json").is_file():
        raise ChunksetNotFoundError(
            f"{set_id} not found in {root}; run: uv run hoptrace data chunk"
        )
    return path


def load_chunks(path: Path) -> list[Chunk]:
    """Read ``chunks.jsonl`` of a chunk set folder."""
    with (path / "chunks.jsonl").open(encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle]


def load_gold(path: Path) -> dict[str, list[GoldFact]]:
    """Read ``gold.jsonl`` of a chunk set folder as ``{qid: [GoldFact, ...]}``."""
    gold = {}
    with (path / "gold.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            gold[row["qid"]] = [
                GoldFact(f["fact_index"], f["doc_id"], tuple(f["chunk_ids"])) for f in row["facts"]
            ]
    return gold
