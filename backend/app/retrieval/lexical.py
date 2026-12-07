"""BM25 keyword retrieval over chunk text, and reciprocal rank fusion with other rankings.

The index is built in memory from the chunk set (a few thousand chunks build in well under
a second), so it needs no storage of its own: the chunk set's content hash pins its input.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"[^\W_]+")

# Function words that carry no topic: dropping them keeps question templates ("Does the
# article from ... suggest that ...") from matching every chunk a little.
# fmt: off
STOPWORDS = frozenset((
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few",
    "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your",
    "yours", "yourself", "yourselves", "s", "t"
))
# fmt: on


def tokenize(text: str) -> list[str]:
    """Lower-cased letter/digit runs, stopwords removed (no stemming)."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 (Lucene's non-negative IDF) over a fixed list of chunks.

    Each chunk carries its outlet (``source``) and publication ``day``, so searches can be
    restricted the same way the vector store's are.
    """

    def __init__(
        self,
        chunk_ids: Sequence[str],
        texts: Sequence[str],
        metadata: Sequence[Mapping[str, str]],
        *,
        k1: float = 1.2,
        b: float = 0.75,
    ) -> None:
        """Index ``texts``; ``metadata[i]`` holds chunk i's ``source`` and ``day``."""
        if not len(chunk_ids) == len(texts) == len(metadata):
            raise ValueError(
                f"{len(chunk_ids)} chunk IDs, {len(texts)} texts, {len(metadata)} metadata rows"
            )
        if not chunk_ids:
            raise ValueError("cannot index zero chunks")
        self._chunk_ids = list(chunk_ids)
        self._sources = np.array([m["source"] for m in metadata])
        self._days = np.array([m["day"] for m in metadata])
        self._vocab: dict[str, int] = {}
        rows, cols, counts = [], [], []
        lengths = np.zeros(len(texts))
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            lengths[row] = len(tokens)
            for term, count in Counter(tokens).items():
                rows.append(row)
                cols.append(self._vocab.setdefault(term, len(self._vocab)))
                counts.append(count)
        tf = sparse.csr_matrix(
            (np.array(counts, dtype=float), (rows, cols)), shape=(len(texts), len(self._vocab))
        )
        n_docs = len(texts)
        df = np.bincount(cols, minlength=len(self._vocab))
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        # weight = idf * tf * (k1 + 1) / (tf + norm), computed on the nonzeros only
        tf_coo = tf.tocoo()
        weights = idf[tf_coo.col] * tf_coo.data * (k1 + 1) / (tf_coo.data + norm[tf_coo.row])
        self._weights = sparse.csc_matrix((weights, (tf_coo.row, tf_coo.col)), shape=tf.shape)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for ``query`` (each distinct query term counted once)."""
        cols = sorted({self._vocab[t] for t in tokenize(query) if t in self._vocab})
        if not cols:
            return np.zeros(len(self._chunk_ids))
        return np.asarray(self._weights[:, cols].sum(axis=1)).ravel()

    def search(
        self,
        query: str,
        limit: int,
        *,
        sources: Sequence[str] | None = None,
        days: Sequence[str] | None = None,
    ) -> list[str]:
        """Up to ``limit`` chunk IDs that share a term with ``query``, best first.

        ``sources`` and ``days`` keep only chunks from those outlets and publication days.
        Ties keep index order, so results are deterministic.
        """
        scores = self.scores(query)
        keep = scores > 0
        if sources is not None:
            keep &= np.isin(self._sources, list(sources))
        if days is not None:
            keep &= np.isin(self._days, list(days))
        rows = np.flatnonzero(keep)
        best = rows[np.lexsort((rows, -scores[rows]))][:limit]
        return [self._chunk_ids[i] for i in best]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> list[str]:
    """Fuse rankings by summing ``weight / (k + rank)`` (rank from 1) for each ID.

    ``weights`` default to 1 per ranking. Ties keep first-seen order, earlier rankings
    first, so the result is deterministic.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"{len(weights)} weights for {len(rankings)} rankings")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])
