"""The single gateway for every paid OpenRouter call."""

import asyncio
import ssl
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

import httpx2
import truststore
from langsmith.run_helpers import trace
from openai import APIStatusError, AsyncOpenAI, PermissionDeniedError

from app.config import Settings
from app.gateway.budget import BudgetGuard, Category, DailyLimitError
from app.gateway.cache import ResponseCache, request_key
from app.gateway.ledger import CallKind, CostSource, Ledger, LedgerEntry
from app.gateway.models import PROVIDER_NAMES
from app.gateway.pricing import PreflightReport, PriceSnapshot, estimate_cost, preflight
from app.gateway.recording import ModelCall, current_calls

RUN_APPROVAL_THRESHOLD_USD = 0.25
_CHAT_SDK_KEYS = frozenset(
    {"model", "messages", "max_tokens", "temperature", "seed", "response_format"}
)
_EMBED_SDK_KEYS = frozenset({"model", "input", "encoding_format"})
_RUN_TYPES: dict[str, Literal["llm", "embedding", "retriever"]] = {
    "chat": "llm",
    "embedding": "embedding",
    "rerank": "retriever",
}
_NO_CREDITS = (
    "OpenRouter refused the call for lack of credits (HTTP 402): add credits to the account "
    "behind OPENROUTER_API_KEY, then rerun; responses already cached cost nothing"
)


def _rerank_tokens(body: Mapping[str, Any], usage: Mapping[str, Any]) -> int:
    """Rerank responses report only ``total_tokens``, all of them input."""
    return int(usage.get("total_tokens") or 0) if "query" in body else 0


class GatewayError(RuntimeError):
    """A call completed (and was billed) but violated a gateway invariant."""


class ProviderMismatchError(GatewayError):
    """OpenRouter served the call from a provider other than the pinned one."""


class ReasoningNotDisabledError(GatewayError):
    """Reasoning tokens were billed although reasoning was disabled."""


class OutOfCreditsError(RuntimeError):
    """OpenRouter refused a call for lack of account credits (HTTP 402)."""


class RunApprovalRequiredError(RuntimeError):
    """A planned run's estimate exceeds $0.25 and no sufficient ``approved_usd`` was given."""


class ApiKeyNotSetError(RuntimeError):
    """OPENROUTER_API_KEY is not set."""


class UncachedCallError(RuntimeError):
    """Raised inside ``Gateway.planning()`` by a call that is not cached: nothing was sent."""

    def __init__(self, category: Category, kind: CallKind, body: Mapping[str, Any]) -> None:
        """Keep the call's ``category``, ``kind`` and ``body`` so a planner can send it later."""
        super().__init__(f"{kind} call for {body['model']} is not cached")
        self.category, self.kind, self.body = category, kind, dict(body)


PlannedCalls = list[tuple[Category, dict[str, Any]]]
_PLANNING: ContextVar[PlannedCalls | None] = ContextVar("gateway_planning", default=None)


@dataclass(frozen=True)
class CallResult:
    """A raw response plus what it cost."""

    response: dict[str, Any]
    cost_usd: float
    cache_hit: bool
    latency_ms: float | None

    @property
    def text(self) -> str:
        """Return the first chat choice's content."""
        return self.response["choices"][0]["message"]["content"] or ""

    @property
    def vectors(self) -> list[list[float]]:
        """Return embedding vectors in input order."""
        return [d["embedding"] for d in sorted(self.response["data"], key=lambda d: d["index"])]

    @property
    def ranking(self) -> list[int]:
        """Return reranked document indices, most relevant first."""
        results = sorted(
            self.response["results"], key=lambda r: (-r["relevance_score"], r["index"])
        )
        return [r["index"] for r in results]


def make_http_client() -> httpx2.AsyncClient:
    """Return an HTTP client that trusts the OS certificate store (TLS-inspecting proxies)."""
    return httpx2.AsyncClient(verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))


def provider_matches(pinned: str, reported: str) -> bool:
    """Compare a pinned slug (``google-ai-studio``) with a reported name (``Google AI Studio``).

    Providers whose display name is not their slug spelled out are listed in
    ``PROVIDER_NAMES`` (``voyageai`` reports as ``VoyageAI by MongoDB``).
    """

    def norm(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    return norm(reported) in {norm(pinned), norm(PROVIDER_NAMES.get(pinned, pinned))}


class Gateway:
    """Cache, budget guard, concurrency limit, ledger and invariant checks around OpenRouter."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        cache: ResponseCache,
        ledger: Ledger,
        guard: BudgetGuard,
        prices: PriceSnapshot,
        concurrency: int = 8,
        run_id: str | None = None,
        replay: bool = False,
        daily_limit_usd: float | None = None,
    ) -> None:
        """Wire the gateway; ``concurrency`` is the maximum number of calls in flight.

        With ``replay``, calls are served from the cache only (an uncached call raises
        ``UncachedCallError``) and a cache hit reports the price the response was first paid
        at, so a replayed run states each query's full cost; the ledger still records $0.

        ``daily_limit_usd`` bounds what ``run_id`` may spend per UTC day, across every
        process that uses that run ID (a paid call beyond it raises ``DailyLimitError``).
        """
        if daily_limit_usd is not None and run_id is None:
            raise ValueError("a daily limit needs a run_id to count spend by")
        if not 1 <= concurrency <= 10:
            raise ValueError("concurrency must be between 1 and 10")
        self._client, self._cache, self._ledger = client, cache, ledger
        self._guard, self._prices, self._run_id = guard, prices, run_id
        self._replay, self._daily_limit_usd = replay, daily_limit_usd
        self._semaphore = asyncio.Semaphore(concurrency)
        self._reserved = dict.fromkeys(Category, 0.0)
        self._out_of_credits = False
        self._refused: dict[str, PermissionDeniedError] = {}
        self._in_flight: set[asyncio.Task[CallResult]] = set()

    def bind_run(self, run_id: str) -> None:
        """Tag later ledger entries with ``run_id``; runs are created after pre-flight."""
        if self._run_id is not None:
            raise RuntimeError(f"gateway already bound to run {self._run_id}")
        self._run_id = run_id

    async def __aenter__(self) -> "Gateway":
        """Use as ``async with build_gateway(settings) as gw:`` so resources are released."""
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Close the HTTP client and both databases."""
        await self.aclose()

    async def aclose(self) -> None:
        """Let calls already sent finish, then close the HTTP client, cache and ledger."""
        await asyncio.gather(*self._in_flight, return_exceptions=True)
        await self._client.close()
        self._cache.close()
        self._ledger.close()

    def preflight_run(
        self,
        calls: Mapping[Category, Sequence[Mapping[str, Any]]],
        approved_usd: float | None = None,
        committed_usd: float = 0.0,
    ) -> dict[Category, PreflightReport]:
        """Estimate a planned run per category; refuse it if it needs approval or breaks caps.

        The approval threshold applies to the run's total, which includes ``committed_usd``:
        the estimates of the run's earlier stages, already sent. Each category's estimate is
        also checked against that category's cap.
        """
        reports = {c: preflight(bodies, self._cache, self._prices) for c, bodies in calls.items()}
        total = committed_usd + sum(r.estimate_usd for r in reports.values())
        uncached = sum(r.calls - r.cached_calls for r in reports.values())
        if total > RUN_APPROVAL_THRESHOLD_USD and (approved_usd is None or total > approved_usd):
            earlier = f" (${committed_usd:.4f} of it in earlier stages)" if committed_usd else ""
            raise RunApprovalRequiredError(
                f"estimate ${total:.4f}{earlier} for {uncached} uncached calls exceeds "
                f"${RUN_APPROVAL_THRESHOLD_USD:.2f}; approve it explicitly (CLI: --approve-usd)"
            )
        spent = self._ledger.spent_by_category()
        for category, report in reports.items():
            self._guard.check(category, report.estimate_usd, spent)
        return reports

    def preflight(
        self,
        category: Category,
        bodies: Iterable[Mapping[str, Any]],
        approved_usd: float | None = None,
    ) -> PreflightReport:
        """Estimate a planned run in one category (see ``preflight_run``)."""
        return self.preflight_run({category: list(bodies)}, approved_usd)[category]

    def is_cached(self, body: Mapping[str, Any]) -> bool:
        """Whether ``body`` would be answered from the cache (a response or a refusal; free)."""
        return request_key(body) in self._cache

    @contextmanager
    def planning(self) -> Iterator[PlannedCalls]:
        """Serve calls from the cache only and list them; sends nothing.

        Inside the block, a call that is not cached raises ``UncachedCallError`` and a call
        the provider refused earlier in this process raises that refusal again. Cache hits
        are listed (category, body) but not written to the ledger. The block is per task
        (a context variable), so other tasks keep sending normally.
        """
        calls: PlannedCalls = []
        token = _PLANNING.set(calls)
        try:
            yield calls
        finally:
            _PLANNING.reset(token)

    async def chat(self, category: Category, body: Mapping[str, Any]) -> CallResult:
        """Send a chat-completions body built by ``app.gateway.models.chat_body``."""
        return await self._call(category, "chat", body)

    async def embed(self, category: Category, body: Mapping[str, Any]) -> CallResult:
        """Send an embeddings body built by ``app.gateway.models.embedding_body``."""
        return await self._call(category, "embedding", body)

    async def rerank(self, category: Category, body: Mapping[str, Any]) -> CallResult:
        """Send a rerank body built by ``app.gateway.models.rerank_body``."""
        return await self._call(category, "rerank", body)

    async def _call(
        self, category: Category, kind: CallKind, body: Mapping[str, Any]
    ) -> CallResult:
        # A child span of the current root trace; sends nothing when tracing is disabled.
        with trace(
            f"{kind}:{body['model']}",
            run_type=_RUN_TYPES[kind],
            inputs={"body": dict(body)},
            metadata={"category": str(category)},
        ) as span:
            result = await self._execute(category, kind, body)
            span.add_metadata(
                {
                    "cost_usd": result.cost_usd,
                    "cache_hit": result.cache_hit,
                    "latency_ms": result.latency_ms,
                    "provider": result.response.get("provider"),
                }
            )
            span.end(outputs=result.response)
            if (calls := current_calls()) is not None:
                calls.append(self._model_call(kind, body, result))
            return result

    def _model_call(self, kind: CallKind, body: Mapping[str, Any], result: CallResult) -> ModelCall:
        usage = result.response.get("usage") or {}
        latency_ms = result.latency_ms
        if result.cache_hit:
            latency_ms = self._ledger.paid_latency_ms(request_key(body))
        return ModelCall(
            kind=kind,
            model=body["model"],
            provider=result.response.get("provider"),
            prompt_tokens=usage.get("prompt_tokens") or _rerank_tokens(body, usage) or None,
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=result.cost_usd,
            latency_ms=latency_ms,
            cached=result.cache_hit,
        )

    async def _execute(
        self, category: Category, kind: CallKind, body: Mapping[str, Any]
    ) -> CallResult:
        key = request_key(body)
        if key not in self._refused and (message := self._cache.refusal(key)) is not None:
            self._refused[key] = _refusal(message)
        if key in self._refused:  # never send a refused request again
            raise self._refused[key]
        cached = self._cache.get(key)
        planned = _PLANNING.get()
        if planned is not None:
            if cached is None:
                raise UncachedCallError(category, kind, body)
            planned.append((category, dict(body)))
            return CallResult(cached, 0.0, cache_hit=True, latency_ms=None)
        if cached is not None:
            self._record(category, kind, body, key, cached, 0.0, "cache", None)
            cost = self._cost(body, cached)[0] if self._replay else 0.0
            return CallResult(cached, cost, cache_hit=True, latency_ms=None)
        if self._replay:
            raise UncachedCallError(category, kind, body)

        if self._out_of_credits:  # it cannot recover mid-run: fail without sending
            raise OutOfCreditsError(_NO_CREDITS)
        estimate = estimate_cost(body, self._prices.price(body["model"]))
        spent = self._ledger.spent_by_category()
        # Count calls already in flight, so concurrent calls cannot jointly overshoot a cap.
        self._guard.check(category, estimate, {c: spent[c] + self._reserved[c] for c in Category})
        self._check_daily_limit(estimate)
        self._reserved[category] += estimate
        try:
            async with self._semaphore:
                # A caller that gives up must not hide a call that will be billed: the call
                # finishes on its own and is recorded, and only the caller is cancelled.
                call = asyncio.create_task(self._send_and_record(category, kind, body, key))
                self._in_flight.add(call)
                call.add_done_callback(self._in_flight.discard)
                return await asyncio.shield(call)
        finally:
            self._reserved[category] -= estimate

    def _check_daily_limit(self, estimate: float) -> None:
        if self._daily_limit_usd is None or self._run_id is None:
            return
        spent = self._ledger.spent_today(self._run_id) + sum(self._reserved.values())
        if spent + estimate > self._daily_limit_usd:
            raise DailyLimitError(
                f"{self._run_id}: ${spent:.4f} of today's ${self._daily_limit_usd:.2f} is spent "
                "and the next call could pass it; the limit resets at 00:00 UTC"
            )

    async def _send_and_record(
        self, category: Category, kind: CallKind, body: Mapping[str, Any], key: str
    ) -> CallResult:
        start = time.perf_counter()
        try:
            response = await self._send(kind, body)
        except PermissionDeniedError as exc:  # e.g. the provider's content filter (HTTP 403)
            self._refused[key] = exc
            self._cache.put_refusal(key, body["model"], exc.message)
            raise
        except APIStatusError as exc:
            if exc.status_code != 402:
                raise
            self._out_of_credits = True
            raise OutOfCreditsError(_NO_CREDITS) from exc
        latency_ms = (time.perf_counter() - start) * 1000
        cost, source = self._cost(body, response)
        self._record(category, kind, body, key, response, cost, source, latency_ms)
        self._verify(body, response)  # after recording: a violating call was still billed
        self._cache.put(key, body["model"], response)
        return CallResult(response, cost, cache_hit=False, latency_ms=latency_ms)

    async def _send(self, kind: str, body: Mapping[str, Any]) -> dict[str, Any]:
        if kind == "rerank":  # no SDK method: the client's generic POST keeps retries and TLS
            return await self._client.post("/rerank", body=dict(body), cast_to=object)
        sdk_keys = _CHAT_SDK_KEYS if kind == "chat" else _EMBED_SDK_KEYS
        sdk_args = {k: v for k, v in body.items() if k in sdk_keys}
        extra = {k: v for k, v in body.items() if k not in sdk_keys}
        if kind == "chat":
            resp = await self._client.chat.completions.create(**sdk_args, extra_body=extra)
        else:
            resp = await self._client.embeddings.create(**sdk_args, extra_body=extra)
        return resp.model_dump(mode="json")

    def _cost(
        self, body: Mapping[str, Any], response: Mapping[str, Any]
    ) -> tuple[float, CostSource]:
        usage = response.get("usage") or {}
        if usage.get("cost") is not None:
            return float(usage["cost"]), "reported"
        price = self._prices.price(body["model"])
        prompt = usage.get("prompt_tokens") or _rerank_tokens(body, usage)
        completion = usage.get("completion_tokens") or 0
        return prompt * price.prompt + completion * price.completion + price.request, "computed"

    @staticmethod
    def _verify(body: Mapping[str, Any], response: Mapping[str, Any]) -> None:
        pinned = body["provider"]["only"][0]
        reported = response.get("provider")
        if reported and not provider_matches(pinned, reported):
            raise ProviderMismatchError(f"pinned {pinned!r} but served by {reported!r}")
        details = (response.get("usage") or {}).get("completion_tokens_details") or {}
        if (details.get("reasoning_tokens") or 0) > 0 and "reasoning" in body:
            raise ReasoningNotDisabledError(
                f"{details['reasoning_tokens']} reasoning tokens billed"
            )

    def _record(
        self,
        category: Category,
        kind: CallKind,
        body: Mapping[str, Any],
        key: str,
        response: Mapping[str, Any],
        cost: float,
        source: CostSource,
        latency_ms: float | None,
    ) -> None:
        usage = response.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        self._ledger.record(
            LedgerEntry(
                category=category,
                kind=kind,
                model=body["model"],
                request_hash=key,
                cost_usd=cost,
                cost_source=source,
                cache_hit=source == "cache",
                provider=response.get("provider"),
                run_id=self._run_id,
                prompt_tokens=usage.get("prompt_tokens") or _rerank_tokens(body, usage) or None,
                completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"),
                latency_ms=latency_ms,
                generation_id=response.get("id"),
            )
        )


def _refusal(message: str) -> PermissionDeniedError:
    """Rebuild a stored refusal as the error the provider first returned (HTTP 403)."""
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1")
    return PermissionDeniedError(message, response=httpx2.Response(403, request=request), body=None)


def build_gateway(
    settings: Settings,
    run_id: str | None = None,
    replay: bool = False,
    daily_limit_usd: float | None = None,
) -> Gateway:
    """Create a gateway from settings, using the latest saved price snapshot.

    ``replay`` serves calls from the cache only, at their original price, and
    ``daily_limit_usd`` bounds what ``run_id`` spends per day (see ``Gateway``).
    """
    if settings.openrouter_api_key is None:
        raise ApiKeyNotSetError("OPENROUTER_API_KEY is not set")
    gateway_dir = settings.data_dir / "gateway"
    approvals = frozenset(
        Category(c.strip()) for c in settings.cap_approvals.split(",") if c.strip()
    )
    prices = PriceSnapshot.load_latest(gateway_dir / "prices")  # fail before opening anything
    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key.get_secret_value(),
        base_url=settings.openrouter_base_url,
        max_retries=5,
        timeout=60.0,
        http_client=make_http_client(),
    )
    return Gateway(
        client=client,
        cache=ResponseCache(gateway_dir / "cache.sqlite"),
        ledger=Ledger(gateway_dir / "ledger.sqlite"),
        guard=BudgetGuard(approved_past_warning=approvals),
        prices=prices,
        concurrency=settings.concurrency,
        run_id=run_id,
        replay=replay,
        daily_limit_usd=daily_limit_usd,
    )
