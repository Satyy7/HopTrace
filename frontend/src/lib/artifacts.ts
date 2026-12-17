/**
 * Shapes of run artifacts that the API passes on as written (they are untyped in its
 * OpenAPI schema). Fractions are in [0, 1]; intervals are 95% bootstrap intervals.
 */

/** One paired test of a declared family: run `b` against run `a` on one metric. */
export interface HolmTest {
  label: string;
  compare: string;
  split: string;
  half?: "design" | "held-out";
  a: string;
  b: string;
  metric: string;
  diff: number;
  diff_ci95: [number, number];
  p: number;
  p_holm: number;
  significant: boolean;
  /** Present when some verdicts were pending: significant whichever way they fall. */
  significant_all_bounds?: boolean;
}

/** A family of tests corrected together with Holm's method. */
export interface HolmFamily {
  run_id: string;
  timestamp: string;
  git_sha: string;
  family: string;
  alpha: number;
  tests: HolmTest[];
}

/** One system on the cost and accuracy plane. */
export interface ParetoSystem {
  label: string;
  run: string;
  parent: string;
  cost_per_1k_usd: number;
  accuracy: number;
  accuracy_ci95: [number, number];
  accuracy_bounds: [number, number];
  frontier: boolean;
}

/** The cost and accuracy table of one split (or half of it). */
export interface ParetoTable {
  run_id: string;
  timestamp: string;
  name: string;
  split: string;
  half?: "design" | "held-out";
  queries: number;
  systems: ParetoSystem[];
}

/** Two runs on the same questions, tested pair by pair; `diff` is `b` minus `a`. */
export interface Comparison {
  a: string;
  b: string;
  split: string;
  half: "design" | "held-out" | null;
  queries: number;
  answers: {
    a: number;
    b: number;
    diff: number;
    diff_ci95: [number, number];
    n: number;
    only_a: number;
    only_b: number;
    /** Exact McNemar test, not corrected for multiple tests. */
    mcnemar_p: number;
  } | null;
}
