"""Run configs: one TOML file per configuration, parsed strictly and hashed into the manifest."""

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class OracleRetrieval(_Strict):
    """Returns each query's gold chunks: an upper bound that checks the metric plumbing."""

    kind: Literal["oracle"]


class RandomRetrieval(_Strict):
    """Returns chunks drawn uniformly at random (seeded per query): the floor."""

    kind: Literal["random"]
    seed: int = 0


Retrieval = Annotated[OracleRetrieval | RandomRetrieval, Field(discriminator="kind")]


class RunConfig(_Strict):
    """Everything that determines a run's outputs (besides code version and data hashes)."""

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=48)
    description: str = ""
    chunkset: str = Field(pattern=r"^chunks-[0-9a-f]{12}$")
    retrieval_depth: int = Field(default=50, ge=1, le=200)
    retrieval: Retrieval

    def sha256(self) -> str:
        """Hash the canonical JSON form, so equal configs match whatever the TOML layout."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(path: Path) -> RunConfig:
    """Parse and validate a TOML run config."""
    with path.open("rb") as handle:
        return RunConfig.model_validate(tomllib.load(handle))
