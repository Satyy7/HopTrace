"""Run configs: one TOML file per configuration, parsed strictly and hashed into the manifest."""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.generation.prompts import PROMPTS


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OracleRetrieval(_Strict):
    """Returns each query's gold chunks: an upper bound that checks the metric plumbing."""

    kind: Literal["oracle"]


class RandomRetrieval(_Strict):
    """Returns chunks drawn uniformly at random (seeded per query): the floor."""

    kind: Literal["random"]
    seed: int = 0


class DenseRetrieval(_Strict):
    """Embeds the query and returns the nearest chunks from the content-hashed index."""

    kind: Literal["dense"]
    embedder: Literal["bge-base-en-v1.5"] = "bge-base-en-v1.5"


class NoRetrieval(_Strict):
    """Retrieves nothing: the generator answers closed-book."""

    kind: Literal["none"]


Retrieval = Annotated[
    OracleRetrieval | RandomRetrieval | DenseRetrieval | NoRetrieval, Field(discriminator="kind")
]


class Generation(_Strict):
    """Answer generation with the approved generator model and a versioned prompt."""

    prompt: str
    max_tokens: int = Field(default=64, ge=1, le=1024)

    @field_validator("prompt")
    @classmethod
    def _known_prompt(cls, name: str) -> str:
        if name not in PROMPTS:
            raise ValueError(f"unknown prompt {name!r}; choose one of {', '.join(PROMPTS)}")
        return name


class RunConfig(_Strict):
    """Everything that determines a run's outputs (besides code version and data hashes)."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=48)
    description: str = ""
    chunkset: str = Field(pattern=r"^chunks-[0-9a-f]{12}$")
    retrieval_depth: int = Field(default=50, ge=1, le=200)
    retrieval: Retrieval
    generation: Generation | None = None

    @model_validator(mode="after")
    def _supported(self) -> "RunConfig":
        closed_book = isinstance(self.retrieval, NoRetrieval)
        if closed_book and self.generation is None:
            raise ValueError("retrieval kind 'none' needs a [generation] section")
        if not closed_book and self.generation is not None:
            raise ValueError("generation is only supported with retrieval kind 'none' so far")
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
