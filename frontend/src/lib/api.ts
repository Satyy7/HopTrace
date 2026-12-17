"use client";

import { useQuery } from "@tanstack/react-query";

import type { components } from "@/lib/api-types";
import type { Comparison, HolmFamily, ParetoTable } from "@/lib/artifacts";

export type RunSummary = components["schemas"]["RunSummary"];
export type Spend = components["schemas"]["Spend"];
export type SystemInfo = components["schemas"]["SystemInfo"];
export type QueryRow = components["schemas"]["QueryRow"];
export type QueryPage = components["schemas"]["QueryPage"];
export type QueryDetail = components["schemas"]["QueryDetail"];

/** What to do when the web server cannot reach the API at all. */
const UNREACHABLE =
  "The API is not answering. Start it from backend/ with: uv run hoptrace serve";

/** A failed request, with the API's own explanation when it gave one. */
export class ApiError extends Error {
  name = "ApiError";
}

/** Fetch JSON from the API; errors carry the API's `detail` message. */
export async function getJson<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { headers: { Accept: "application/json" } });
  } catch {
    throw new ApiError(UNREACHABLE);
  }
  const isJson = response.headers.get("content-type")?.includes("application/json");
  if (!isJson) throw new ApiError(UNREACHABLE);
  const body: unknown = await response.json();
  if (!response.ok) {
    const detail = (body as { detail?: unknown }).detail;
    const message = typeof detail === "string" ? detail : `Request failed (${response.status})`;
    throw new ApiError(message);
  }
  return body as T;
}

/** Every eval run on the dev split, in start order. */
export function useRuns() {
  return useQuery({ queryKey: ["runs", "dev"], queryFn: () => getJson<RunSummary[]>("/api/runs") });
}

/** The newest Holm-corrected table of every declared family of tests. */
export function useSignificance() {
  return useQuery({
    queryKey: ["significance"],
    queryFn: () => getJson<HolmFamily[]>("/api/significance"),
  });
}

/** The newest cost and accuracy table. */
export function usePareto() {
  return useQuery({ queryKey: ["pareto"], queryFn: () => getJson<ParetoTable>("/api/pareto") });
}

/** Spend by category from the cost ledger; refreshed every half minute. */
export function useSpend() {
  return useQuery({
    queryKey: ["spend"],
    queryFn: () => getJson<Spend>("/api/spend"),
    refetchInterval: 30_000,
  });
}

/** The systems that answer live questions, and the runs that measured them. */
export function useSystems() {
  return useQuery({ queryKey: ["systems"], queryFn: () => getJson<SystemInfo[]>("/api/systems") });
}

/** A page of one question type from a run; `enabled` waits until the run is known. */
export function useRunQuestions(runId: string | null | undefined, questionType: string, limit = 40) {
  return useQuery({
    queryKey: ["queries", runId, questionType, limit],
    queryFn: () =>
      getJson<QueryPage>(
        `/api/runs/${runId}/queries?question_type=${questionType}&limit=${limit}`,
      ),
    enabled: Boolean(runId),
  });
}

/** The API's largest page of questions. */
const PAGE = 200;

/** Every question of a run, fetched page by page. Finished runs never change. */
async function allQuestions(runId: string): Promise<QueryRow[]> {
  const page = (offset: number) =>
    getJson<QueryPage>(`/api/runs/${runId}/queries?limit=${PAGE}&offset=${offset}`);
  const first = await page(0);
  const offsets: number[] = [];
  for (let offset = PAGE; offset < first.total; offset += PAGE) offsets.push(offset);
  const rest = await Promise.all(offsets.map(page));
  return [first, ...rest].flatMap((p) => p.items);
}

/** Every question of a run. */
export function useAllQuestions(runId: string | null) {
  return useQuery({
    queryKey: ["all-queries", runId],
    queryFn: () => allQuestions(runId!),
    enabled: Boolean(runId),
    staleTime: Infinity,
  });
}

/** One question of a run, with its gold facts and everything retrieved for it. */
export function useQuestion(runId: string, qid: string) {
  return useQuery({
    queryKey: ["query", runId, qid],
    queryFn: () => getJson<QueryDetail>(`/api/runs/${runId}/queries/${encodeURIComponent(qid)}`),
    staleTime: Infinity,
  });
}

/** Run `b` against run `a`, on all their questions or on one half of dev. */
export function useComparison(a: string | null, b: string | null, half?: "held-out") {
  return useQuery({
    queryKey: ["compare", a, b, half],
    queryFn: () =>
      getJson<Comparison>(`/api/compare?a=${a}&b=${b}${half ? `&half=${half}` : ""}`),
    enabled: Boolean(a && b && a !== b),
    staleTime: Infinity,
  });
}
