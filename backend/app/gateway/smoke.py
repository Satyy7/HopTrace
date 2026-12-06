"""End-to-end gateway smoke test: one tiny chat call and one tiny embedding call."""

from app.gateway.budget import Category
from app.gateway.client import Gateway
from app.gateway.models import EMBEDDER, GENERATOR, chat_body, embedding_body
from app.gateway.tracing import Tracer

CHAT_BODY = chat_body(
    GENERATOR, [{"role": "user", "content": "Reply with exactly one word: ok"}], max_tokens=5
)
EMBED_BODY = embedding_body(EMBEDDER, ["HopTrace smoke test"])


async def run_smoke(gateway: Gateway, tracer: Tracer, *, send: bool) -> list[str]:
    """Return report lines. Without ``send`` only the pre-flight estimate is computed.

    With ``send`` each request is made twice: the second must be a $0 cache hit.
    """
    report = gateway.preflight(Category.DEBUG, [CHAT_BODY, EMBED_BODY])
    lines = [
        f"pre-flight: {report.calls} calls, {report.cached_calls} cached, "
        f"estimate ${report.estimate_usd:.8f}"
    ]
    if not send:
        return [*lines, "dry run: nothing sent (add --send)"]
    with tracer.root("smoke", kind="live", sample_key="smoke", inputs={"purpose": "smoke"}) as root:
        for attempt in ("first", "repeat"):
            chat = await gateway.chat(Category.DEBUG, CHAT_BODY)
            usage = chat.response.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            lines.append(
                f"{attempt:6} chat  text={chat.text!r} cost=${chat.cost_usd:.8f} "
                f"cache_hit={chat.cache_hit} provider={chat.response.get('provider')!r} "
                f"tokens={usage.get('prompt_tokens')}/{usage.get('completion_tokens')} "
                f"reasoning={details.get('reasoning_tokens')} latency_ms={chat.latency_ms}"
            )
            emb = await gateway.embed(Category.DEBUG, EMBED_BODY)
            lines.append(
                f"{attempt:6} embed dims={len(emb.vectors[0])} cost=${emb.cost_usd:.8f} "
                f"cache_hit={emb.cache_hit} provider={emb.response.get('provider')!r} "
                f"latency_ms={emb.latency_ms}"
            )
        lines.append(f"trace: {root.trace_id if root is not None else 'not traced'}")
    return lines
