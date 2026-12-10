from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.config import REPO_ROOT
from app.data.multihop import Evidence, Query, QueryType, load_dataset
from app.data.splits import (
    LockedSplitError,
    Split,
    SplitIntegrityError,
    _allocate,
    halve,
    load_split,
    make_splits,
    type_counts,
    write_splits,
)

REAL_RAW = REPO_ROOT / "data" / "raw" / "multihop-rag"
COMMITTED = REPO_ROOT / "data" / "splits"


def _evidence(doc: int) -> Evidence:
    return Evidence(
        title=f"t{doc}",
        author=None,
        source="s",
        category="c",
        published_at=datetime(2023, 10, 1, tzinfo=UTC),
        url=f"https://example.com/{doc}",
        fact="f",
    )


def _queries() -> list[Query]:
    """160 queries: 4 types x 40; answerable ones cite 2 or 3 documents (strata of 20)."""
    queries = []
    for t in QueryType:
        for i in range(40):
            n_docs = 0 if t is QueryType.NULL else 2 + i % 2
            queries.append(
                Query(
                    query=f"{t} question {i}",
                    answer="a",
                    question_type=t,
                    evidence_list=tuple(_evidence(d) for d in range(n_docs)),
                )
            )
    return queries


def test_splits_are_disjoint_complete_and_stratified() -> None:
    queries = _queries()
    splits = make_splits(queries, smoke_size=10, pilot_size=20)
    dev, test, smoke, pilot = (set(splits[s]) for s in Split)
    assert dev.isdisjoint(test)
    assert dev | test == {q.qid for q in queries}
    assert smoke <= dev and pilot <= dev
    assert type_counts(queries, splits[Split.PILOT]) == {str(t): 5 for t in QueryType}
    # The pilot draw does not disturb the other splits.
    without = make_splits(queries, smoke_size=10, pilot_size=0)
    assert all(without[s] == splits[s] for s in (Split.DEV, Split.TEST, Split.SMOKE))
    assert len(make_splits(queries, pilot_size=10_000)[Split.PILOT]) == len(dev)
    assert len(test) == 48  # 30% of each stratum: six of 20 (6 each) and null's 40 (12)
    assert type_counts(queries, splits[Split.TEST]) == {str(t): 12 for t in QueryType}
    assert sum(type_counts(queries, splits[Split.SMOKE]).values()) == 10
    assert all(splits[s] == sorted(splits[s]) for s in Split)


def test_halves_are_seeded_stratified_and_cover_the_split() -> None:
    queries = _queries()
    dev = make_splits(queries)[Split.DEV]
    design, held_out = halve(queries, dev)
    assert sorted(design + held_out) == dev and set(design).isdisjoint(held_out)
    assert type_counts(queries, design) == type_counts(queries, held_out)  # 28 of each type
    assert halve(queries[::-1], dev[::-1]) == (design, held_out)
    assert halve(queries, dev, seed=1)[0] != design


def test_splits_ignore_input_order_and_depend_on_seed() -> None:
    queries = _queries()
    assert make_splits(queries) == make_splits(list(reversed(queries)))
    assert make_splits(queries)[Split.TEST] != make_splits(queries, seed=1)[Split.TEST]


def test_smoke_allocation_uses_largest_remainder() -> None:
    assert _allocate({"a": 5, "b": 3, "c": 2}, 4) == {"a": 2, "b": 1, "c": 1}
    assert _allocate({"a": 1, "b": 1}, 1) == {"a": 1, "b": 0}  # ties broken by key


def test_write_then_verify_never_overwrites(tmp_path: Path) -> None:
    splits = make_splits(_queries())
    assert all(line.endswith("written") for line in write_splits(splits, tmp_path))
    assert all(line.endswith("verified") for line in write_splits(splits, tmp_path))
    assert load_split(Split.DEV, tmp_path) == splits[Split.DEV]
    assert (tmp_path / "dev.txt.sha256").read_text("utf-8").endswith("  dev.txt\n")


def test_missing_list_is_restored_from_hash(tmp_path: Path) -> None:
    # A fresh clone has only the committed hashes; the lists are rebuilt and checked.
    splits = make_splits(_queries())
    write_splits(splits, tmp_path)
    for split in Split:
        (tmp_path / f"{split}.txt").unlink()
    write_splits(splits, tmp_path)
    assert load_split(Split.SMOKE, tmp_path) == splits[Split.SMOKE]


def test_rebuild_that_disagrees_with_committed_hash_fails(tmp_path: Path) -> None:
    write_splits(make_splits(_queries()), tmp_path)
    with pytest.raises(SplitIntegrityError, match=r"differs from dev\.txt\.sha256"):
        write_splits(make_splits(_queries(), seed=1), tmp_path)


def test_edited_split_file_is_rejected(tmp_path: Path) -> None:
    splits = make_splits(_queries())
    write_splits(splits, tmp_path)
    (tmp_path / "dev.txt").write_text("q-tampered\n", encoding="utf-8")
    with pytest.raises(SplitIntegrityError, match="does not match"):
        load_split(Split.DEV, tmp_path)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "dev.txt").write_text("q-tampered\n", encoding="utf-8")
    with pytest.raises(SplitIntegrityError, match="differs from the rebuilt split"):
        write_splits({Split.DEV: splits[Split.DEV]}, fresh)


def test_missing_split_files_point_to_the_command(tmp_path: Path) -> None:
    with pytest.raises(SplitIntegrityError, match="hoptrace data split"):
        load_split(Split.DEV, tmp_path)


def test_test_split_is_locked_by_default(tmp_path: Path) -> None:
    splits = make_splits(_queries())
    write_splits(splits, tmp_path)
    with pytest.raises(LockedSplitError, match="locked"):
        load_split(Split.TEST, tmp_path)
    assert load_split(Split.TEST, tmp_path, allow_test=True) == splits[Split.TEST]


@pytest.mark.skipif(
    not REAL_RAW.exists() or not (COMMITTED / "dev.txt.sha256").exists(),
    reason="dataset or committed split hashes not present",
)
def test_real_splits_match_committed_hashes(tmp_path: Path) -> None:
    for split in Split:
        (tmp_path / f"{split}.txt.sha256").write_bytes(
            (COMMITTED / f"{split}.txt.sha256").read_bytes()
        )
    lines = write_splits(make_splits(load_dataset(REAL_RAW).queries), tmp_path)
    assert [line.split(",")[0] for line in lines] == [
        "dev: 1789 queries",
        "test: 767 queries",
        "smoke: 30 queries",
        "pilot: 300 queries",
    ]
