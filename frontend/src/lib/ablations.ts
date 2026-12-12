/**
 * Joins significance tests with run summaries into what the Overview and Ablations pages
 * show. Nothing here computes a metric: every number comes from a run artifact.
 */

import type { RunSummary } from "@/lib/api";
import type { HolmFamily, HolmTest, ParetoTable } from "@/lib/artifacts";

/** The family of judged ablations over the whole dev split. */
export const ABLATION_FAMILY = "dev-ablations-judged";

/** The family that tests the router on the half of dev its rules were not designed on. */
export const ROUTER_FAMILY = "router-held-out";

/**
 * The tests that make up the climb, in order: each adds one change to the system before
 * it. They must chain (each test's `a` is the previous test's `b`).
 */
export const CLIMB_TESTS = [
  "naive RAG vs closed-book",
  "outlet quota (answers)",
  "Qwen3 embedder (answers)",
  "date quota (answers)",
  "hybrid BM25 w0.25 (answers)",
];

/** What each metric measures, in the words a reader would use. */
export const METRICS: Record<string, string> = {
  answer_correct: "Answer accuracy",
  "doc_complete@10": "Every evidence article in the top 10",
  "chunk_complete@10": "Every evidence passage in the top 10",
};

/** How a test came out: a gain or a loss that survived the correction, or neither. */
export type Outcome = "gain" | "loss" | "flat";

/** A test counts only if it is significant whichever way any pending verdicts fall. */
export function outcome(test: HolmTest): Outcome {
  const significant = test.significant && (test.significant_all_bounds ?? true);
  if (!significant) return "flat";
  return test.diff > 0 ? "gain" : "loss";
}

/** The configuration a run was made from: its id without the timestamp. */
export function configOf(runId: string): string {
  return runId.replace(/-\d{8}T\d{6}Z(-\d+)?$/, "");
}

/** A short name for a run: the Pareto table's label for its configuration, if it has one. */
export function labelFor(runId: string, pareto: ParetoTable | undefined): string {
  const config = configOf(runId);
  const system = pareto?.systems.find((s) => configOf(s.run) === config);
  return system?.label ?? config.replace(/-judged$/, "");
}

/** One rung of the climb: a system and, from the second rung on, the test that led to it. */
export interface Rung {
  run: RunSummary;
  label: string;
  test: HolmTest | null;
}

/** A family by name, or an error that says which artifact is missing. */
export function familyNamed(families: HolmFamily[], name: string): HolmFamily {
  const family = families.find((f) => f.family === name);
  if (!family) {
    throw new Error(`No significance table for the family "${name}" yet; run (from backend/): uv run hoptrace holm ../configs/families/${name}.toml`);
  }
  return family;
}

/** Build the climb from the ablation family; throws if a test is missing or breaks the chain. */
export function buildClimb(
  family: HolmFamily,
  runs: RunSummary[],
  pareto: ParetoTable | undefined,
): Rung[] {
  const byId = new Map(runs.map((r) => [r.run_id, r]));
  const runFor = (runId: string): RunSummary => {
    const run = byId.get(runId);
    if (!run?.correct) throw new Error(`Run ${runId} is missing or has no judged answers`);
    return run;
  };
  const rungs: Rung[] = [];
  for (const label of CLIMB_TESTS) {
    const test = family.tests.find((t) => t.label === label);
    if (!test) throw new Error(`The test "${label}" is not in ${family.run_id}`);
    const previous = rungs.at(-1);
    if (previous && previous.run.run_id !== test.a) {
      throw new Error(`The test "${label}" does not start from ${previous.run.run_id}`);
    }
    if (!previous) rungs.push({ run: runFor(test.a), label: labelFor(test.a, pareto), test: null });
    rungs.push({ run: runFor(test.b), label: labelFor(test.b, pareto), test });
  }
  return rungs;
}

/** Answer-accuracy tests of a family that made things worse, worst first. */
export function regressions(family: HolmFamily): HolmTest[] {
  return family.tests
    .filter((t) => t.metric === "answer_correct" && t.diff < 0)
    .sort((x, y) => x.diff - y.diff);
}

/** A family's tests grouped by metric, in the order of `METRICS`. */
export function byMetric(family: HolmFamily): [string, HolmTest[]][] {
  const groups = new Map<string, HolmTest[]>();
  for (const test of family.tests) {
    groups.set(test.metric, [...(groups.get(test.metric) ?? []), test]);
  }
  const order = Object.keys(METRICS);
  const rank = (metric: string) => (order.includes(metric) ? order.indexOf(metric) : order.length);
  return [...groups.entries()].sort(([x], [y]) => rank(x) - rank(y));
}
