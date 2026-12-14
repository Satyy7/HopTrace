"use client";

import { useQuery } from "@tanstack/react-query";

import type { components } from "@/lib/api-types";
import type { HolmFamily, ParetoTable } from "@/lib/artifacts";

export type RunSummary = components["schemas"]["RunSummary"];
export type Spend = components["schemas"]["Spend"];
export type SystemInfo = components["schemas"]["SystemInfo"];
export type QueryRow = components["schemas"]["QueryRow"];
export type QueryPage = components["schemas"]["QueryPage"];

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
