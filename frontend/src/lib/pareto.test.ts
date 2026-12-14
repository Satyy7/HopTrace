import assert from "node:assert/strict";
import { test } from "node:test";

import type { HolmFamily, HolmTest, ParetoSystem, ParetoTable } from "./artifacts.ts";
import {
  accuracyDomain,
  chartSystems,
  costChange,
  costDomain,
  dominatedBy,
  frontier,
  frontierSteps,
  spreadLabels,
  staircase,
  testsOn,
  ticks,
} from "./pareto.ts";

function system(label: string, cost: number, accuracy: number, onFrontier: boolean): ParetoSystem {
  return {
    label,
    run: `${label}-20261209T000000Z`,
    parent: `${label}-20261208T000000Z`,
    cost_per_1k_usd: cost,
    accuracy,
    accuracy_ci95: [accuracy - 0.03, accuracy + 0.03],
    accuracy_bounds: [accuracy - 0.02, accuracy + 0.02],
    frontier: onFrontier,
  };
}

/** A small table shaped like the real one: one very cheap system, a cluster, a costly tail. */
const TABLE: ParetoTable = {
  run_id: "pareto-dev-held-out-20261210T054934Z",
  timestamp: "2026-12-10T05:49:34+00:00",
  name: "pareto-dev-held-out",
  split: "dev",
  half: "held-out",
  queries: 895,
  systems: [
    system("closed", 0.0046, 0.497, true),
    system("naive", 0.0874, 0.693, false),
    system("quota", 0.0874, 0.766, true),
    system("hybrid", 0.0883, 0.832, true),
    system("qwen", 0.0886, 0.797, false),
    system("router", 0.0986, 0.844, true),
    system("agent", 0.1007, 0.834, false),
  ],
};

const byLabel = (label: string) => TABLE.systems.find((s) => s.label === label)!;

test("a system far cheaper than the rest is left off the chart", () => {
  const { plotted, offChart } = chartSystems(TABLE);
  assert.deepEqual(offChart.map((s) => s.label), ["closed"]);
  assert.equal(plotted.length, TABLE.systems.length - 1);
});

test("axes hold every plotted system with room to spare", () => {
  const { plotted } = chartSystems(TABLE);
  const [low, high] = costDomain(plotted);
  assert.ok(Math.abs(low - 0.08) < 1e-9 && Math.abs(high - 0.105) < 1e-9);
  assert.deepEqual(accuracyDomain(plotted), [0.65, 0.9]);
});

test("ticks land on round values without floating-point noise", () => {
  assert.deepEqual(ticks([0.08, 0.12], 0.01), [0.08, 0.09, 0.1, 0.11, 0.12]);
  assert.deepEqual(ticks([0.65, 0.9], 0.05), [0.65, 0.7, 0.75, 0.8, 0.85, 0.9]);
});

test("the frontier is read from the artifact, cheapest first", () => {
  assert.deepEqual(frontier(TABLE).map((s) => s.label), ["closed", "quota", "hybrid", "router"]);
});

test("a dominated system names the most accurate frontier system that beats it", () => {
  assert.equal(dominatedBy(byLabel("naive"), TABLE)?.label, "quota");
  assert.equal(dominatedBy(byLabel("qwen"), TABLE)?.label, "hybrid");
  assert.equal(dominatedBy(byLabel("agent"), TABLE)?.label, "router");
  assert.equal(dominatedBy(byLabel("router"), TABLE), null);
});

test("frontier steps give the gain and extra cost over the previous system", () => {
  const steps = frontierSteps(TABLE);
  assert.equal(steps[0]!.from, null);
  assert.equal(steps[0]!.gain, null);
  const last = steps.at(-1)!;
  assert.equal(last.from?.label, "hybrid");
  assert.ok(Math.abs(last.gain! - 0.012) < 1e-9);
  assert.ok(Math.abs(last.extraCost! - 0.0103) < 1e-9);
});

test("only answer tests between systems of the table, on its questions, are kept", () => {
  const base: HolmTest = {
    label: "router vs hybrid",
    compare: "compare-20261210T050122Z",
    split: "dev",
    half: "held-out",
    a: byLabel("hybrid").run,
    b: byLabel("router").run,
    metric: "answer_correct",
    diff: 0.012,
    diff_ci95: [-0.009, 0.03],
    p: 0.31,
    p_holm: 0.53,
    significant: false,
  };
  const family: HolmFamily = {
    run_id: "holm-20261210T050203Z",
    timestamp: "",
    git_sha: "",
    family: "router-held-out",
    alpha: 0.05,
    tests: [
      base,
      { ...base, half: "design" },
      { ...base, metric: "doc_complete@10" },
      { ...base, a: "elsewhere-20261209T000000Z" },
    ],
  };
  assert.deepEqual(testsOn(family, TABLE), [base]);
});

test("the staircase runs across, then up, then on to the right edge", () => {
  const path = staircase([{ x: 10, y: 90 }, { x: 30, y: 50 }, { x: 70, y: 40 }], 100);
  assert.equal(path, "M 10 90 H 30 V 50 H 70 V 40 H 100");
  assert.equal(staircase([], 100), "");
});

test("cost changes read as words, not huge percentages", () => {
  assert.equal(costChange(0.0874, 0.0874), "no extra cost");
  assert.equal(costChange(0.0882, 0.0883), "under 1% more");
  assert.equal(costChange(0.0883, 0.0986), "+12%");
  assert.equal(costChange(0.0046, 0.0874), "19 times the cost");
});

test("crowded labels move up, labels with room stay beside their points", () => {
  assert.deepEqual(spreadLabels([200, 120, 110], 14), [200, 120, 106]);
  assert.deepEqual(spreadLabels([50, 100], 14), [50, 100]);
});
