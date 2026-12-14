/**
 * Live questions: the request, the events the API streams back, and the client that reads
 * them. Shapes follow POST /api/ask; a stream always ends with `done` or `error`.
 */

import { SseParser } from "./sse.ts";

export type SystemName = "router" | "hybrid" | "agent" | "naive";

/** A question, the system to answer it, and whether to use recorded calls only ($0). */
export interface AskRequest {
  question: string;
  system: SystemName;
  replay: boolean;
}

/** A passage that went to the generator. */
export interface Passage {
  rank: number;
  chunk_id: string;
  source: string;
  published_at: string;
  title: string;
  text: string;
}

/** Each step's result. `*_refused` is the provider's content-filter message. */
export interface StepData {
  route: { shape: string; config: string };
  decompose: { queries: string[]; decompose_refused?: string };
  retrieve: { ranking: string[]; sources: Passage[] };
  answer: { answer: string; abstained: boolean; answer_notes?: string; answer_refused?: string };
}

export type StepName = keyof StepData;

/** One finished step: its result, what it cost and how long it took. */
export type Step = {
  [K in StepName]: { name: K; data: StepData[K]; cost_usd: number; latency_ms: number };
}[StepName];

/** The totals at the end of a stream; with `replay`, `cost_usd` is the price first paid. */
export interface Totals {
  cost_usd: number;
  latency_ms: number;
  replay: boolean;
}

/** Why a question got no answer: a code from the stream, or a refused request. */
export interface AskFailure {
  code: "not_recorded" | "daily_limit" | "budget" | "upstream" | "internal" | "request";
  message: string;
}

/** What the stream reports, in order. */
export type AskEvent =
  | { kind: "step"; step: Step }
  | { kind: "done"; totals: Totals }
  | { kind: "error"; failure: AskFailure };

const STEPS: readonly string[] = ["route", "decompose", "retrieve", "answer"];
const UNREACHABLE =
  "The API is not answering. Start it from backend/ with: uv run hoptrace serve";

/** The message of a refused request: FastAPI's `detail`, a string or a list of problems. */
async function refusal(response: Response): Promise<string> {
  try {
    const { detail } = (await response.json()) as { detail?: unknown };
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d) => (d as { msg?: string }).msg ?? String(d)).join("; ");
    }
  } catch {
    // Not JSON: the web server answered for an API that is not running.
  }
  return response.status >= 500 ? UNREACHABLE : `Request refused (${response.status})`;
}

/** Turn one server-sent event into what the stream reports; null for unknown events. */
export function toEvent(event: string, data: string): AskEvent | null {
  const payload: unknown = JSON.parse(data);
  if (STEPS.includes(event)) {
    return { kind: "step", step: { name: event, ...(payload as object) } as Step };
  }
  if (event === "done") return { kind: "done", totals: payload as Totals };
  if (event === "error") return { kind: "error", failure: payload as AskFailure };
  return null;
}

/**
 * Ask a question and yield each event as it arrives. Aborting `signal` closes the
 * connection; the server then sends no further call.
 */
export async function* streamAsk(request: AskRequest, signal: AbortSignal): AsyncGenerator<AskEvent> {
  let response: Response;
  try {
    response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify(request),
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    yield { kind: "error", failure: { code: "request", message: UNREACHABLE } };
    return;
  }
  const isStream = response.headers.get("content-type")?.includes("text/event-stream");
  if (!response.ok || !isStream || !response.body) {
    yield { kind: "error", failure: { code: "request", message: await refusal(response) } };
    return;
  }
  const parser = new SseParser();
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let finished = false;
  try {
    while (!finished) {
      const { value, done } = await reader.read();
      if (done) break;
      for (const message of parser.push(value)) {
        const event = toEvent(message.event, message.data);
        if (!event) continue;
        yield event;
        finished ||= event.kind !== "step";
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!finished) {
    const message = "The connection closed before the answer finished. Try again.";
    yield { kind: "error", failure: { code: "request", message } };
  }
}
