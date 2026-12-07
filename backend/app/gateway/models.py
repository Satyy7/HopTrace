"""Approved paid models, each pinned to one provider, and the request bodies built from them.

Every request body comes from here, so every call carries its pinned provider and an
explicit reasoning setting.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

ModelKind = Literal["chat", "embedding", "rerank"]


@dataclass(frozen=True)
class ModelSpec:
    """A model pinned to one OpenRouter provider (and optionally one quantization)."""

    model: str
    provider: str
    kind: ModelKind
    quantization: str | None = None
    reasoning: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        """Chat models must state their reasoning setting explicitly (no hidden thinking costs)."""
        if self.kind == "chat" and self.reasoning is None:
            raise ValueError(f"{self.model}: chat models need an explicit reasoning setting")

    def provider_prefs(self) -> dict[str, Any]:
        """Return OpenRouter provider preferences that allow only the pinned provider."""
        prefs: dict[str, Any] = {"only": [self.provider], "allow_fallbacks": False}
        if self.quantization is not None:
            prefs["quantizations"] = [self.quantization]
        return prefs


GENERATOR = ModelSpec(
    "qwen/qwen3.7-flash", provider="alibaba", kind="chat", reasoning={"enabled": False}
)
JUDGE = ModelSpec(
    "google/gemini-3.1-flash-lite",
    provider="google-ai-studio",
    kind="chat",
    reasoning={"effort": "none"},
)
EMBEDDER = ModelSpec(
    "qwen/qwen3-embedding-8b", provider="nebius", kind="embedding", quantization="bf16"
)
# Display names OpenRouter reports for providers whose name is not just their slug.
PROVIDER_NAMES: dict[str, str] = {"voyageai": "VoyageAI by MongoDB"}

RERANKERS: dict[str, ModelSpec] = {
    spec.model: spec
    for spec in (
        ModelSpec("cohere/rerank-5-fast", provider="cohere", kind="rerank"),
        ModelSpec("mongodb/rerank-2.5", provider="voyageai", kind="rerank"),
    )
}
APPROVED: tuple[ModelSpec, ...] = (GENERATOR, JUDGE, EMBEDDER, *RERANKERS.values())


def chat_body(
    spec: ModelSpec,
    messages: Sequence[Mapping[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = 0,
    response_format: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a chat-completions body. ``max_tokens`` is required so cost is bounded."""
    if spec.kind != "chat":
        raise ValueError(f"{spec.model} is a {spec.kind} model, not chat")
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    body: dict[str, Any] = {
        "model": spec.model,
        "messages": [dict(m) for m in messages],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "provider": spec.provider_prefs(),
        "reasoning": dict(spec.reasoning or {}),
    }
    if seed is not None:
        body["seed"] = seed
    if response_format is not None:
        body["response_format"] = dict(response_format)
    return body


def embedding_body(spec: ModelSpec, texts: Sequence[str]) -> dict[str, Any]:
    """Build an embeddings body for a batch of texts.

    ``encoding_format`` is explicit so the SDK cannot substitute its own default
    (older SDKs silently requested base64), keeping the hashed body equal to the sent body.
    """
    if spec.kind != "embedding":
        raise ValueError(f"{spec.model} is a {spec.kind} model, not embedding")
    if not texts:
        raise ValueError("texts must not be empty")
    return {
        "model": spec.model,
        "input": list(texts),
        "encoding_format": "float",
        "provider": spec.provider_prefs(),
    }


def rerank_body(spec: ModelSpec, query: str, documents: Sequence[str]) -> dict[str, Any]:
    """Build a rerank body scoring every document (no ``top_n``: the full order is kept)."""
    if spec.kind != "rerank":
        raise ValueError(f"{spec.model} is a {spec.kind} model, not rerank")
    if not documents:
        raise ValueError("documents must not be empty")
    return {
        "model": spec.model,
        "query": query,
        "documents": list(documents),
        "provider": spec.provider_prefs(),
    }
