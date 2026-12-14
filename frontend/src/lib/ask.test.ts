import assert from "node:assert/strict";
import { afterEach, test } from "node:test";

import { type AskEvent, streamAsk, toEvent } from "./ask.ts";

const request = { question: "Q?", system: "router" as const, replay: true };
const realFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = realFetch;
});

/** Serve `chunks` as an event stream, one network read each. */
function serveStream(chunks: string[]) {
  globalThis.fetch = async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(new TextEncoder().encode(chunk));
        controller.close();
      },
    });
    return new Response(body, { headers: { "content-type": "text/event-stream" } });
  };
}

async function collect(): Promise<AskEvent[]> {
  const events: AskEvent[] = [];
  for await (const event of streamAsk(request, new AbortController().signal)) events.push(event);
  return events;
}

test("steps, then the totals, in the order they arrive", async () => {
  serveStream([
    'event: route\ndata: {"data": {"shape": "lookup", "config": "c"}, "cost_usd": 0.0, ',
    '"latency_ms": 0.1}\n\nevent: done\ndata: {"cost_usd": 0.0001, "latency_ms": 250, "replay": true}\n\n',
  ]);
  const events = await collect();
  assert.equal(events.length, 2);
  assert.deepEqual(events[0], {
    kind: "step",
    step: { name: "route", data: { shape: "lookup", config: "c" }, cost_usd: 0, latency_ms: 0.1 },
  });
  assert.deepEqual(events[1], {
    kind: "done",
    totals: { cost_usd: 0.0001, latency_ms: 250, replay: true },
  });
});

test("an error event ends the stream with its code and message", async () => {
  serveStream(['event: error\ndata: {"code": "not_recorded", "message": "ask it live"}\n\n']);
  assert.deepEqual(await collect(), [
    { kind: "error", failure: { code: "not_recorded", message: "ask it live" } },
  ]);
});

test("a stream that closes early is reported, not left hanging", async () => {
  serveStream(['event: route\ndata: {"data": {}, "cost_usd": 0, "latency_ms": 1}\n\n']);
  const events = await collect();
  assert.equal(events.at(-1)?.kind, "error");
});

test("a refused request carries the API's explanation", async () => {
  globalThis.fetch = async () =>
    Response.json({ detail: [{ msg: "String should have at least 1 character" }] }, { status: 422 });
  assert.deepEqual(await collect(), [
    {
      kind: "error",
      failure: { code: "request", message: "String should have at least 1 character" },
    },
  ]);
});

test("an API that is not running says how to start it", async () => {
  globalThis.fetch = async () => new Response("Internal Server Error", { status: 500 });
  const [event] = await collect();
  assert.match(event?.kind === "error" ? event.failure.message : "", /uv run hoptrace serve/);
});

test("unknown events are ignored", () => {
  assert.equal(toEvent("ping", "{}"), null);
});
