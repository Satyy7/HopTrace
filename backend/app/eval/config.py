"""Run configs: one TOML file per configuration, parsed strictly and hashed into the manifest."""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agent.prompts import CHECK_PROMPTS, DECOMPOSE_PROMPTS
from app.generation.prompts import PROMPTS, get_prompt
from app.retrieval.passages import Headers


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OracleRetrieval(_Strict):
    """Returns each query's gold chunks: an upper bound that checks the metric plumbing."""

    kind: Literal["oracle"]


class RandomRetrieval(_Strict):
    """Returns chunks drawn uniformly at random (seeded per query): the floor."""

    kind: Literal["random"]
    seed: int = 0


class BM25(_Strict):
    """Okapi BM25 parameters (Lucene defaults)."""

    k1: float = Field(default=1.2, gt=0, le=3)
    b: float = Field(default=0.75, ge=0, le=1)


class LexicalRetrieval(_Strict):
    """Ranks chunks by BM25 keyword match on their text: the classic baseline."""

    kind: Literal["bm25"]
    bm25: BM25 = BM25()


class Hybrid(_Strict):
    """Fuse each dense ranking with a BM25 ranking under the same filters (RRF).

    Every vector search (unfiltered, per outlet, per day) gets a keyword search with the
    same restriction, and the two rankings are merged by reciprocal rank fusion, the BM25
    ranking's votes scaled by ``bm25_weight`` (the dense ranking's weigh 1).
    """

    bm25: BM25 = BM25()
    rrf_k: int = Field(default=60, ge=1, le=1000)
    bm25_weight: float = Field(default=1.0, gt=0, le=1)


class DenseRetrieval(_Strict):
    """Embeds the query and returns the nearest chunks from the content-hashed index.

    ``embedder`` is local bge-base-en-v1.5 (CPU, free) or Qwen3-Embedding-8B through the
    gateway (paid, pinned provider).

    ``outlets`` uses the news outlets a question names (queries without one are unchanged):
    ``"filter"`` ranks chunks from the named outlets first, then the rest of the unfiltered
    ranking; ``"quota"`` interleaves one ranking per named outlet with the unfiltered one,
    so evidence from outlets the question does not name can still surface.

    ``dates = "quota"`` adds, ahead of those, one ranking per publication day the question
    names (restricted to the named outlets, if any), interleaved the same way.

    ``hybrid`` fuses every vector search with a BM25 search (see ``Hybrid``).

    ``headers = "outlet-day-title"`` indexes each chunk with its article's outlet, UTC
    publication day and title prefixed (embeddings and BM25 alike); unset, the chunk text
    as-is.

    ``max_per_article`` keeps at most that many chunks of one article ahead of other
    articles' chunks; the rest move behind them (nothing is dropped).
    """

    kind: Literal["dense"]
    embedder: Literal["bge-base-en-v1.5", "qwen3-embedding-8b"] = "bge-base-en-v1.5"
    outlets: Literal["filter", "quota"] | None = None
    dates: Literal["quota"] | None = None
    hybrid: Hybrid | None = None
    headers: Headers | None = None
    max_per_article: int | None = Field(default=None, ge=1, le=10)

    @model_validator(mode="after")
    def _quota_modes(self) -> "DenseRetrieval":
        if self.dates is not None and self.outlets == "filter":
            raise ValueError("dates = 'quota' interleaves rankings; use it with outlets = 'quota'")
        return self


class NoRetrieval(_Strict):
    """Retrieves nothing: the generator answers closed-book."""

    kind: Literal["none"]


Retrieval = Annotated[
    OracleRetrieval | RandomRetrieval | LexicalRetrieval | DenseRetrieval | NoRetrieval,
    Field(discriminator="kind"),
]


class Generation(_Strict):
    """Answer generation with the approved generator model and a versioned prompt."""

    prompt: str
    max_tokens: int = Field(default=64, ge=1, le=1024)
    context_k: int | None = Field(default=None, ge=1, le=50)

    @field_validator("prompt")
    @classmethod
    def _known_prompt(cls, name: str) -> str:
        if name not in PROMPTS:
            raise ValueError(f"unknown prompt {name!r}; choose one of {', '.join(PROMPTS)}")
        return name


class Rerank(_Strict):
    """Reorder the top ``depth`` retrieved chunks with an approved API reranker."""

    model: Literal["cohere/rerank-5-fast", "mongodb/rerank-2.5"]
    depth: int = Field(default=30, ge=2, le=100)


class Correction(_Strict):
    """Check the evidence before answering, and search again for reports it lacks.

    The generator model (``check_prompt``, reasoning off, ``max_tokens`` output) reads the
    question, its search queries and the excerpts the answer prompt would get, and names a
    new search query for each report it cannot find. Each such query adds up to
    ``per_query`` new chunks, which replace the lowest-ranked excerpts the check did not
    cite. At most ``max_rounds`` searches; the last one is not checked again.
    """

    check_prompt: str = "check-v1"
    max_rounds: int = Field(default=2, ge=1, le=3)
    per_query: int = Field(default=2, ge=1, le=5)
    max_tokens: int = Field(default=96, ge=16, le=512)

    @field_validator("check_prompt")
    @classmethod
    def _known_prompt(cls, name: str) -> str:
        if name not in CHECK_PROMPTS:
            raise ValueError(f"unknown prompt {name!r}; choose one of {', '.join(CHECK_PROMPTS)}")
        return name


class Agent(_Strict):
    """Search once per report the question refers to, then merge the rankings.

    The generator model splits the question into at most ``max_claims`` search queries
    (``decompose_prompt``, reasoning off, ``max_tokens`` output). Each query, and the
    question itself if ``include_question``, gets the full dense retrieval (quotas, hybrid
    and all); the rankings are interleaved round-robin, question first. With
    ``question_lead``, the question's own top chunks keep the first slots and the
    interleaving fills the rest.
    """

    decompose_prompt: str = "decompose-v1"
    max_claims: int = Field(default=4, ge=1, le=6)
    max_tokens: int = Field(default=160, ge=16, le=512)
    include_question: bool = True
    question_lead: int | None = Field(default=None, ge=1, le=50)
    correction: Correction | None = None

    @model_validator(mode="after")
    def _lead_needs_question(self) -> "Agent":
        if self.question_lead is not None and not self.include_question:
            raise ValueError("question_lead needs include_question = true")
        return self

    @field_validator("decompose_prompt")
    @classmethod
    def _known_prompt(cls, name: str) -> str:
        if name not in DECOMPOSE_PROMPTS:
            raise ValueError(
                f"unknown prompt {name!r}; choose one of {', '.join(DECOMPOSE_PROMPTS)}"
            )
        return name


class RunConfig(_Strict):
    """Everything that determines a run's outputs (besides code version and data hashes)."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=48)
    description: str = ""
    chunkset: str = Field(pattern=r"^chunks-[0-9a-f]{12}$")
    retrieval_depth: int = Field(default=50, ge=1, le=200)
    retrieval: Retrieval
    rerank: Rerank | None = None
    agent: Agent | None = None
    generation: Generation | None = None

    @model_validator(mode="after")
    def _consistent(self) -> "RunConfig":
        retrieves = not isinstance(self.retrieval, NoRetrieval)
        if self.agent is not None:
            retrieval = self.retrieval
            if (
                not isinstance(retrieval, DenseRetrieval)
                or retrieval.embedder != "qwen3-embedding-8b"
            ):
                raise ValueError(
                    "[agent] embeds its search queries through the API: use dense "
                    "retrieval with embedder = 'qwen3-embedding-8b'"
                )
            if self.rerank is not None:
                raise ValueError("[agent] and [rerank] cannot be combined")
            if self.agent.correction is not None and self.generation is None:
                raise ValueError(
                    "[agent.correction] checks the excerpts the answer prompt gets: "
                    "add a [generation] section"
                )
        if self.rerank is not None:
            if not retrieves:
                raise ValueError("[rerank] needs retrieval to rerank")
            if self.rerank.depth > self.retrieval_depth:
                raise ValueError("rerank depth cannot exceed retrieval_depth")
        generation = self.generation
        if generation is None:
            if not retrieves:
                raise ValueError("retrieval kind 'none' needs a [generation] section")
            return self
        if get_prompt(generation.prompt).uses_context != retrieves:
            raise ValueError(
                f"prompt {generation.prompt!r} does not fit retrieval kind {self.retrieval.kind!r}"
            )
        if retrieves != (generation.context_k is not None):
            raise ValueError("context_k is required with retrieval, and only then")
        if generation.context_k is not None and generation.context_k > self.retrieval_depth:
            raise ValueError("context_k cannot exceed retrieval_depth")
        return self

    def canonical(self) -> dict[str, object]:
        """JSON form with unset optional sections left out, so adding one keeps old hashes."""
        return self.model_dump(mode="json", exclude_none=True)

    def sha256(self) -> str:
        """Hash the canonical JSON form, so equal configs match whatever the TOML layout."""
        canonical = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(path: Path) -> RunConfig:
    """Parse and validate a TOML run config."""
    with path.open("rb") as handle:
        return RunConfig.model_validate(tomllib.load(handle))
