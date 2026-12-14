import assert from "node:assert/strict";
import { test } from "node:test";

import { buildClimb, byMetric, CLIMB_TESTS, configOf, labelFor, outcome, regressions } from "./ablations.ts";
import type { RunSummary } from "./api.ts";
import type { HolmFamily, HolmTest, ParetoTable } from "./artifacts.ts";

function holmTest(overrides: Partial<HolmTest>): HolmTest {
  return {
    label: "t",
    compare: "compare-20261209T060000Z",
    split: "dev",
    a: "a-20261209T000000Z",
    b: "b-20261209T000000Z",
    metric: "answer_correct",
    diff: 0.05,
    diff_ci95: [0.02, 0.08],
    p: 0.001,
    p_holm: 0.01,
    significant: true,
    ...overrides,
  };
}

function run(runId: string, mean: number): RunSummary {
  return {
    run_id: runId,
    config: configOf(runId),
    description: "",
    split: "dev",
    status: "complete",
    git_dirty: false,
    started_at: "",
    judged_from: null,
    queries: 10,
    errors: 0,
    evidence: null,
    correct: { mean, ci95: [mean - 0.01, mean + 0.01], n: 10 },
    correct_if_pending_right: null,
    pending: 0,
    cost_per_1k_usd: null,
  };
}

const runIds = ["r0", "r1", "r2", "r3", "r4", "r5"].map((r) => `${r}-judged-20261209T000000Z`);
const chain = CLIMB_TESTS.map((label, i) =>
  holmTest({ label, a: runIds[i], b: runIds[i + 1], compare: `compare-${i}` }),
);
const family = (tests: HolmTest[]): HolmFamily => ({
  run_id: "holm-20261209T060536Z",
  timestamp: "",
  git_sha: "",
  family: "dev-ablations-judged",
  alpha: 0.05,
  tests,
});
const runs = runIds.map((r, i) => run(r, 0.5 + i * 0.05));

test("a significant test is a gain or a loss by the sign of its difference", () => {
  assert.equal(outcome(holmTest({ diff: 0.03 })), "gain");
  assert.equal(outcome(holmTest({ diff: -0.03 })), "loss");
  assert.equal(outcome(holmTest({ significant: false })), "flat");
});

test("a test counts only if it is significant for every pending verdict", () => {
  assert.equal(outcome(holmTest({ significant_all_bounds: false })), "flat");
});

test("labels come from the Pareto table, matched by configuration", () => {
  const pareto = {
    systems: [{ run: "r1-judged-20261209T112425Z", label: "+ outlet quota" }],
  } as ParetoTable;
  assert.equal(labelFor("r1-judged-20261209T000000Z", pareto), "+ outlet quota");
  assert.equal(labelFor("r9-judged-20261209T000000Z", pareto), "r9");
});

test("the climb starts from the first test's baseline and follows the chain", () => {
  const rungs = buildClimb(family(chain), runs, undefined);
  assert.deepEqual(
    rungs.map((r) => r.run.run_id),
    runIds,
  );
  assert.equal(rungs[0]!.test, null);
  assert.equal(rungs[1]!.test!.label, CLIMB_TESTS[0]);
});

test("the climb refuses tests that do not chain", () => {
  const broken = chain.map((t, i) => (i === 2 ? { ...t, a: runIds[0]! } : t));
  assert.throws(() => buildClimb(family(broken), runs, undefined), /does not start from/);
});

test("the climb names a missing test or run", () => {
  assert.throws(() => buildClimb(family(chain.slice(1)), runs, undefined), /is not in/);
  assert.throws(() => buildClimb(family(chain), runs.slice(1), undefined), /missing/);
});

test("regressions are answer-accuracy losses, worst first", () => {
  const tests = [
    holmTest({ compare: "x", diff: -0.01 }),
    holmTest({ compare: "y", diff: -0.03 }),
    holmTest({ compare: "z", diff: -0.05, metric: "doc_complete@10" }),
    holmTest({ compare: "w", diff: 0.02 }),
  ];
  assert.deepEqual(
    regressions(family(tests)).map((t) => t.compare),
    ["y", "x"],
  );
});

test("tables follow the metric order, unknown metrics last", () => {
  const tests = [
    holmTest({ metric: "new_metric" }),
    holmTest({ metric: "chunk_complete@10" }),
    holmTest({ metric: "answer_correct" }),
  ];
  assert.deepEqual(
    byMetric(family(tests)).map(([metric]) => metric),
    ["answer_correct", "chunk_complete@10", "new_metric"],
  );
});
