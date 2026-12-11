"""Deterministic dev/test/smoke/pilot splits, verified against committed SHA-256 files.

- **dev / test:** ~70/30, stratified by query type and number of evidence documents, with a
  fixed seed. Queries are ordered by ``qid`` before shuffling, so file order cannot change
  the split.
- **smoke:** 30 dev queries, allocated across query types in proportion to dev.
- **pilot:** 300 dev queries, allocated the same way, drawn with their own seeded generator
  (so adding it changed no other split). Used to compare paid options cheaply before a
  full dev run.
- **design / held-out halves:** ``halve`` cuts a split in two, stratified by query type, for
  hand-written rules: they are written on the design half and scored on the other.
- Each split is a text file of sorted qids. Its SHA-256 lives next to it in
  ``<split>.txt.sha256`` (the only split files under version control), so any change to a
  split is detected on load.
- The test split is locked: ``load_split`` refuses it unless ``allow_test=True`` is passed.
  The CLI passes it only when ``HOPTRACE_ALLOW_TEST_SPLIT=1`` is set, for the final evaluation.
"""

import hashlib
import random
from collections import defaultdict
from enum import StrEnum
from pathlib import Path

from app.data.multihop import Query, QueryType, load_dataset

SEED = 20231206
TEST_FRACTION = 0.30
SMOKE_SIZE = 30
PILOT_SIZE = 300


class Split(StrEnum):
    """The query splits."""

    DEV = "dev"
    TEST = "test"
    SMOKE = "smoke"
    PILOT = "pilot"


class LockedSplitError(PermissionError):
    """The test split was requested without the explicit unlock flag."""


class SplitIntegrityError(RuntimeError):
    """A split file is missing, differs from its committed hash, or would change on rebuild."""


def _stratum(query: Query) -> tuple[str, int]:
    return str(query.question_type), len({e.url for e in query.evidence_list})


def _allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Split ``total`` across keys in proportion to ``counts`` (largest remainder)."""
    size = sum(counts.values())
    exact = {k: total * n / size for k, n in counts.items()}
    alloc = {k: int(v) for k, v in exact.items()}
    by_remainder = sorted(counts, key=lambda k: (-(exact[k] - alloc[k]), k))
    for key in by_remainder[: total - sum(alloc.values())]:
        alloc[key] += 1
    return alloc


def make_splits(
    queries: list[Query] | tuple[Query, ...],
    seed: int = SEED,
    test_fraction: float = TEST_FRACTION,
    smoke_size: int = SMOKE_SIZE,
    pilot_size: int = PILOT_SIZE,
) -> dict[Split, list[str]]:
    """Return sorted qid lists for each split; the same inputs always give the same split."""
    strata: dict[tuple[str, int], list[Query]] = defaultdict(list)
    for query in sorted(queries, key=lambda q: q.qid):
        strata[_stratum(query)].append(query)

    rng = random.Random(seed)
    dev: list[Query] = []
    test: list[Query] = []
    for key in sorted(strata):
        members = strata[key]
        rng.shuffle(members)
        n_test = round(len(members) * test_fraction)
        test += members[:n_test]
        dev += members[n_test:]

    by_type: dict[str, list[Query]] = defaultdict(list)
    for query in sorted(dev, key=lambda q: q.qid):
        by_type[str(query.question_type)].append(query)
    smoke: list[Query] = []
    allocation = _allocate({t: len(qs) for t, qs in by_type.items()}, smoke_size)
    for query_type in sorted(by_type):
        smoke += rng.sample(by_type[query_type], allocation[query_type])

    pilot_rng = random.Random(f"{seed}:pilot")
    pilot: list[Query] = []
    allocation = _allocate({t: len(qs) for t, qs in by_type.items()}, min(pilot_size, len(dev)))
    for query_type in sorted(by_type):
        pilot += pilot_rng.sample(by_type[query_type], allocation[query_type])

    return {
        Split.DEV: sorted(q.qid for q in dev),
        Split.TEST: sorted(q.qid for q in test),
        Split.SMOKE: sorted(q.qid for q in smoke),
        Split.PILOT: sorted(q.qid for q in pilot),
    }


def halve(
    queries: list[Query] | tuple[Query, ...], qids: list[str], seed: int = SEED
) -> tuple[list[str], list[str]]:
    """Cut ``qids`` into a design and a held-out half, stratified by query type (sorted)."""
    wanted = set(qids)
    by_type: dict[str, list[str]] = defaultdict(list)
    for query in sorted(queries, key=lambda q: q.qid):
        if query.qid in wanted:
            by_type[str(query.question_type)].append(query.qid)
    rng = random.Random(f"{seed}:halves")
    design: list[str] = []
    held_out: list[str] = []
    for query_type in sorted(by_type):
        members = by_type[query_type]
        rng.shuffle(members)
        middle = len(members) // 2
        design += members[:middle]
        held_out += members[middle:]
    return sorted(design), sorted(held_out)


def _content(qids: list[str]) -> bytes:
    return ("\n".join(qids) + "\n").encode("utf-8")


def _paths(splits_dir: Path, split: Split) -> tuple[Path, Path]:
    path = splits_dir / f"{split}.txt"
    return path, path.with_name(path.name + ".sha256")


def _recorded_hash(hash_path: Path) -> str:
    return hash_path.read_text(encoding="utf-8").split()[0]


def write_splits(splits: dict[Split, list[str]], splits_dir: Path) -> list[str]:
    """Write split files and hashes, or check existing ones; return one status line each.

    Existing files are never overwritten: if a committed hash or a split file disagrees with
    the freshly computed split, ``SplitIntegrityError`` is raised.
    """
    splits_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for split, qids in splits.items():
        path, hash_path = _paths(splits_dir, split)
        content = _content(qids)
        digest = hashlib.sha256(content).hexdigest()
        if hash_path.exists() and _recorded_hash(hash_path) != digest:
            raise SplitIntegrityError(f"{split}: rebuilt split differs from {hash_path.name}")
        if path.exists() and path.read_bytes() != content:
            raise SplitIntegrityError(f"{split}: {path.name} differs from the rebuilt split")
        status = "verified" if path.exists() and hash_path.exists() else "written"
        if not path.exists():
            path.write_bytes(content)
        if not hash_path.exists():
            hash_path.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
        lines.append(f"{split}: {len(qids)} queries, sha256 {digest[:12]}, {status}")
    return lines


def load_split(split: Split, splits_dir: Path, *, allow_test: bool = False) -> list[str]:
    """Return the qids of ``split`` after checking them against the committed hash."""
    if split is Split.TEST and not allow_test:
        raise LockedSplitError(
            "test split locked; set HOPTRACE_ALLOW_TEST_SPLIT=1 for the final evaluation only"
        )
    path, hash_path = _paths(splits_dir, split)
    if not path.exists() or not hash_path.exists():
        raise SplitIntegrityError(f"{split}: split files missing; run: uv run hoptrace data split")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != _recorded_hash(hash_path):
        raise SplitIntegrityError(f"{split}: {path.name} does not match {hash_path.name}")
    return content.decode("utf-8").split()


def dev_halves(data_dir: Path) -> dict[str, list[str]]:
    """Cut dev into the half hand-written rules are designed on and the held-out half."""
    queries = load_dataset(data_dir / "raw" / "multihop-rag").queries
    design, held_out = halve(queries, load_split(Split.DEV, data_dir / "splits"))
    return {"design": design, "held-out": held_out}


def type_counts(queries: list[Query] | tuple[Query, ...], qids: list[str]) -> dict[str, int]:
    """Count the queries of each type among ``qids``."""
    wanted = set(qids)
    counts = {str(t): 0 for t in QueryType}
    for query in queries:
        if query.qid in wanted:
            counts[str(query.question_type)] += 1
    return counts
