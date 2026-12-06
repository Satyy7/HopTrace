"""The pipeline interface the runner evaluates, plus the reference pipelines."""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from app.data.chunking import Chunk
from app.data.gold import GoldFact
from app.data.multihop import Query
from app.eval.config import OracleRetrieval, RandomRetrieval, RunConfig


@dataclass(frozen=True)
class QueryOutput:
    """What a pipeline returns for one query.

    ``chunk_ids`` is the ranked retrieval (None if the pipeline does not retrieve);
    ``answer`` is the short answer (None if it does not generate).
    """

    chunk_ids: tuple[str, ...] | None
    answer: str | None
    cost_usd: float = 0.0


class Pipeline(Protocol):
    """Anything that turns a query into a ``QueryOutput``."""

    async def run(self, query: Query) -> QueryOutput:
        """Process one query."""
        ...


class OraclePipeline:
    """Retrieves exactly the gold chunks, in evidence order (null queries get nothing)."""

    def __init__(self, gold: Mapping[str, Sequence[GoldFact]], depth: int) -> None:
        """Serve rankings from the gold mapping, cut to ``depth``."""
        self._gold = gold
        self._depth = depth

    async def run(self, query: Query) -> QueryOutput:
        """Return the query's gold chunk IDs."""
        ranked = dict.fromkeys(cid for fact in self._gold[query.qid] for cid in fact.chunk_ids)
        return QueryOutput(tuple(ranked)[: self._depth], None)


class RandomPipeline:
    """Retrieves ``depth`` chunks uniformly at random; the draw depends only on seed and qid."""

    def __init__(self, chunk_ids: Sequence[str], depth: int, seed: int) -> None:
        """Sample from ``chunk_ids``."""
        self._chunk_ids = list(chunk_ids)
        self._depth = min(depth, len(self._chunk_ids))
        self._seed = seed

    async def run(self, query: Query) -> QueryOutput:
        """Return a seeded random ranking."""
        rng = random.Random(f"{self._seed}:{query.qid}")
        return QueryOutput(tuple(rng.sample(self._chunk_ids, self._depth)), None)


def build_pipeline(
    config: RunConfig, chunks: Sequence[Chunk], gold: Mapping[str, Sequence[GoldFact]]
) -> Pipeline:
    """Instantiate the pipeline a config describes."""
    match config.retrieval:
        case OracleRetrieval():
            return OraclePipeline(gold, config.retrieval_depth)
        case RandomRetrieval(seed=seed):
            return RandomPipeline([c.chunk_id for c in chunks], config.retrieval_depth, seed)
