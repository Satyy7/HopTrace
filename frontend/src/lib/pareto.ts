/**
 * Reads the cost and accuracy table for the Pareto page. The frontier itself comes from
 * the artifact; this only decides what the chart shows and how to describe it.
 */

import type { HolmFamily, HolmTest, ParetoSystem, ParetoTable } from "@/lib/artifacts";

/**
 * Systems drawn on the chart, and those left off it: a system that costs less than half
 * the median would squeeze every other system into a sliver of the axis.
 */
export function chartSystems(table: ParetoTable): {
  plotted: ParetoSystem[];
  offChart: ParetoSystem[];
} {
  const costs = table.systems.map((s) => s.cost_per_1k_usd).sort((a, b) => a - b);
  const median = costs[Math.floor(costs.length / 2)] ?? 0;
  const offChart = table.systems.filter((s) => s.cost_per_1k_usd < median / 2);
  return { plotted: table.systems.filter((s) => !offChart.includes(s)), offChart };
}

/**
 * The cost axis, in whole half-cents per 1,000 questions, with room on the left for the
 * labels that sit beside the cheapest systems.
 */
export function costDomain(systems: ParetoSystem[]): [number, number] {
  const costs = systems.map((s) => s.cost_per_1k_usd);
  const step = 0.005;
  return [
    Math.floor((Math.min(...costs) - step) / step) * step,
    Math.ceil((Math.max(...costs) + step / 2) / step) * step,
  ];
}

/** The accuracy axis, in steps of five points, holding every system's interval. */
export function accuracyDomain(systems: ParetoSystem[]): [number, number] {
  const lows = systems.map((s) => s.accuracy_ci95[0]);
  const highs = systems.map((s) => s.accuracy_ci95[1]);
  return [Math.floor(Math.min(...lows) * 20) / 20, Math.ceil(Math.max(...highs) * 20) / 20];
}

/** Evenly spaced ticks from `low` to `high`, rounded so that floating point does not show. */
export function ticks([low, high]: [number, number], step: number): number[] {
  const out: number[] = [];
  for (let i = Math.ceil(low / step - 1e-9); i * step <= high + 1e-9; i++) {
    out.push(Number((i * step).toFixed(6)));
  }
  return out;
}

/** Systems on the frontier, cheapest first. */
export function frontier(table: ParetoTable): ParetoSystem[] {
  return table.systems
    .filter((s) => s.frontier)
    .sort((a, b) => a.cost_per_1k_usd - b.cost_per_1k_usd);
}

/**
 * The frontier system that beats `system`: no more expensive and at least as accurate.
 * When several do, the most accurate is named. Null for a system on the frontier.
 */
export function dominatedBy(system: ParetoSystem, table: ParetoTable): ParetoSystem | null {
  if (system.frontier) return null;
  const better = frontier(table).filter(
    (f) => f.cost_per_1k_usd <= system.cost_per_1k_usd && f.accuracy >= system.accuracy,
  );
  return better.sort((a, b) => b.accuracy - a.accuracy)[0] ?? null;
}

/** One move along the frontier: what the next system adds over the one before it. */
export interface FrontierStep {
  system: ParetoSystem;
  /** The frontier system before it, or null for the cheapest. */
  from: ParetoSystem | null;
  /** Accuracy gained, as a difference of fractions. */
  gain: number | null;
  /** Extra cost per 1,000 questions, in dollars. */
  extraCost: number | null;
}

/** The frontier as a sequence of moves, cheapest first. */
export function frontierSteps(table: ParetoTable): FrontierStep[] {
  return frontier(table).map((system, i, all) => {
    const from = i > 0 ? all[i - 1]! : null;
    return {
      system,
      from,
      gain: from ? system.accuracy - from.accuracy : null,
      extraCost: from ? system.cost_per_1k_usd - from.cost_per_1k_usd : null,
    };
  });
}

/** How much more one cost is than another, in words: "no extra cost", "+12%", "19 times the cost". */
export function costChange(from: number, to: number): string {
  if (to - from < 0.00005) return "no extra cost";
  const ratio = to / from;
  if (ratio >= 2) return `${Math.round(ratio)} times the cost`;
  const percent = Math.round((ratio - 1) * 100);
  return percent < 1 ? "under 1% more" : `+${percent}%`;
}

/** Tests of a family that compare two systems of the table on the table's questions. */
export function testsOn(family: HolmFamily, table: ParetoTable): HolmTest[] {
  const runs = new Set(table.systems.map((s) => s.run));
  return family.tests.filter(
    (t) =>
      t.metric === "answer_correct" &&
      t.split === table.split &&
      t.half === table.half &&
      runs.has(t.a) &&
      runs.has(t.b),
  );
}

/**
 * The frontier drawn as a staircase in chart coordinates: across at each system's accuracy
 * until the next system's cost, then up to its accuracy, and on to the right edge.
 */
export function staircase(points: { x: number; y: number }[], right: number): string {
  if (!points.length) return "";
  const [first, ...rest] = points;
  let path = `M ${first!.x} ${first!.y}`;
  for (const p of rest) path += ` H ${p.x} V ${p.y}`;
  return `${path} H ${right}`;
}

/**
 * Vertical positions for labels stacked beside their points: each label keeps its point's
 * height unless that would crowd the label below it, in which case it moves up.
 */
export function spreadLabels(ys: number[], gap: number): number[] {
  const order = ys.map((y, i) => [y, i] as const).sort((a, b) => b[0] - a[0]);
  const out = [...ys];
  let below = Infinity;
  for (const [y, i] of order) {
    out[i] = Math.min(y, below - gap);
    below = out[i]!;
  }
  return out;
}
