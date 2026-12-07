"""Pinned-provider price snapshots and the pre-flight cost estimator."""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2

from app.gateway.cache import ResponseCache, request_key
from app.gateway.models import ModelSpec

# Deliberately pessimistic (English averages ~4 chars/token): estimates must not undershoot.
CHARS_PER_TOKEN = 3.0
MESSAGE_OVERHEAD_TOKENS = 4
RERANK_DOCUMENT_OVERHEAD_TOKENS = 8  # special tokens per (query, document) pair


@dataclass(frozen=True)
class Price:
    """USD prices for one model on its pinned provider endpoint."""

    prompt: float
    completion: float
    request: float
    endpoint_tag: str


@dataclass(frozen=True)
class PriceSnapshot:
    """Prices for every approved model, as fetched at one point in time."""

    fetched_at: str
    prices: Mapping[str, Price]

    def price(self, model: str) -> Price:
        """Return the price for ``model`` or fail loudly if it is not in the snapshot."""
        if model not in self.prices:
            raise KeyError(f"{model} not in price snapshot from {self.fetched_at}")
        return self.prices[model]

    def save(self, directory: Path) -> Path:
        """Write the snapshot as ``<directory>/<timestamp>.json`` and return the path."""
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.fetched_at.replace(':', '-')}.json"
        payload = {
            "fetched_at": self.fetched_at,
            "prices": {m: asdict(p) for m, p in self.prices.items()},
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load_latest(cls, directory: Path) -> "PriceSnapshot":
        """Load the newest snapshot in ``directory``."""
        files = sorted(directory.glob("*.json"))
        if not files:
            raise FileNotFoundError(
                f"no price snapshot in {directory}; run: uv run hoptrace prices"
            )
        data = json.loads(files[-1].read_text(encoding="utf-8"))
        prices = {m: Price(**p) for m, p in data["prices"].items()}
        return cls(fetched_at=data["fetched_at"], prices=prices)


def select_endpoint(spec: ModelSpec, endpoints: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
    """Return the endpoint matching the pinned provider (and quantization, if pinned).

    Tags look like ``alibaba``, ``nebius/bf16`` or ``google-ai-studio/flex``; only the
    plain tag or ``<provider>/<quantization>`` match, never tiers such as ``/flex``.
    """
    wanted = {spec.provider}
    if spec.quantization is not None:
        wanted = {f"{spec.provider}/{spec.quantization}"}
    matches = [e for e in endpoints if e.get("tag") in wanted]
    if len(matches) != 1:
        raise LookupError(
            f"{spec.model}: expected one endpoint tagged {wanted}, got {len(matches)}"
        )
    return matches[0]


def fetch_snapshot(
    specs: Sequence[ModelSpec], client: httpx2.Client, base_url: str
) -> PriceSnapshot:
    """Fetch current prices for ``specs`` from OpenRouter's public endpoints API."""
    prices: dict[str, Price] = {}
    for spec in specs:
        resp = client.get(f"{base_url.rstrip('/')}/models/{spec.model}/endpoints")
        resp.raise_for_status()
        endpoint = select_endpoint(spec, resp.json()["data"]["endpoints"])
        pricing = endpoint["pricing"]
        prices[spec.model] = Price(
            prompt=float(pricing.get("prompt", 0)),
            completion=float(pricing.get("completion", 0)),
            request=float(pricing.get("request", 0)),
            endpoint_tag=endpoint["tag"],
        )
    return PriceSnapshot(fetched_at=datetime.now(UTC).isoformat(timespec="seconds"), prices=prices)


def estimate_tokens(text: str) -> int:
    """Return a pessimistic token count for ``text``."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_cost(body: Mapping[str, Any], price: Price) -> float:
    """Return an upper-bound USD estimate for one request (full ``max_tokens`` output)."""
    if "messages" in body:
        prompt = sum(
            estimate_tokens(m["content"]) + MESSAGE_OVERHEAD_TOKENS for m in body["messages"]
        )
        completion = int(body["max_tokens"])
    elif "query" in body:  # rerank: the query is billed once per document, plus framing
        documents = [
            estimate_tokens(d) + RERANK_DOCUMENT_OVERHEAD_TOKENS for d in body["documents"]
        ]
        prompt = estimate_tokens(body["query"]) * len(documents) + sum(documents)
        completion = 0
    else:
        prompt = sum(estimate_tokens(t) for t in body["input"])
        completion = 0
    return prompt * price.prompt + completion * price.completion + price.request


@dataclass(frozen=True)
class PreflightReport:
    """Pre-flight estimate for a planned run; cached requests are counted at $0."""

    calls: int
    cached_calls: int
    estimate_usd: float


def preflight(
    bodies: Iterable[Mapping[str, Any]], cache: ResponseCache, snapshot: PriceSnapshot
) -> PreflightReport:
    """Estimate the cost of sending ``bodies``, skipping those already in ``cache``."""
    calls = cached = 0
    total = 0.0
    for body in bodies:
        calls += 1
        if request_key(body) in cache:
            cached += 1
        else:
            total += estimate_cost(body, snapshot.price(body["model"]))
    return PreflightReport(calls=calls, cached_calls=cached, estimate_usd=total)
