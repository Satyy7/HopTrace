"use client";

import Link from "next/link";

import { CiAxis, CiPlot, diffDomain } from "@/components/ci-plot";
import { Climb } from "@/components/climb";
import { Source } from "@/components/source";
import { ErrorState, Loading } from "@/components/states";
import {
  ABLATION_FAMILY,
  buildClimb,
  familyNamed,
  labelFor,
  outcome,
  regressions,
  ROUTER_FAMILY,
} from "@/lib/ablations";
import { type RunSummary, usePareto, useRuns, useSignificance } from "@/lib/api";
import type { HolmFamily, HolmTest, ParetoTable } from "@/lib/artifacts";
import { count, pct, points, pointsRange, pValue } from "@/lib/format";
import { cn } from "@/lib/utils";

/** What one test found, as a sentence a reader can check against the plot beside it. */
function Finding({ test, pareto }: { test: HolmTest; pareto: ParetoTable }) {
  const result = outcome(test);
  const accuracy = (run: string) => pareto.systems.find((s) => s.run === run)?.accuracy;
  const a = accuracy(test.a);
  const b = accuracy(test.b);
  return (
    <div>
      <p className="font-semibold first-letter:uppercase">{test.label}</p>
      <p>
        {a !== undefined && b !== undefined && (
          <>
            {pct(b)} against {pct(a)},{" "}
          </>
        )}
        <span className={cn("font-semibold", result === "gain" && "marker")}>
          {points(test.diff)} pts
        </span>
      </p>
      <p className="text-meta text-pencil">
        95% CI {pointsRange(test.diff_ci95)}, Holm p {pValue(test.p_holm)},{" "}
        {result === "flat" ? "not significant" : "significant"}
      </p>
    </div>
  );
}

/** The router against the systems it routes between, on questions its rules never saw. */
function RouterResult({ family, pareto }: { family: HolmFamily; pareto: ParetoTable }) {
  const domain = diffDomain(family.tests.map((t) => t.diff_ci95));
  const n = family.tests[0] && pareto.half === family.tests[0].half ? pareto.queries : null;
  return (
    <section aria-labelledby="router">
      <h2 id="router" className="text-title font-bold">
        Routing by question shape
      </h2>
      <p className="mt-2 max-w-prose text-pencil">
        Free rules on the question text send each question to the system that suits its shape.
        Measured on the half of dev the rules were not written on
        {n !== null && <>, {count(n)} questions</>}.
      </p>
      <div className="mt-5 space-y-4">
        {family.tests.map((test) => (
          <div key={test.compare} className="grid grid-cols-[1fr_11rem] items-center gap-4">
            <Finding test={test} pareto={pareto} />
            <CiPlot diff={test.diff} ci={test.diff_ci95} domain={domain} result={outcome(test)} />
          </div>
        ))}
        <div className="grid grid-cols-[1fr_11rem] gap-4">
          <span className="text-right text-meta text-pencil">Difference, points</span>
          <CiAxis domain={domain} />
        </div>
      </div>
      <Source runId={family.run_id} scope="dev split, held-out half" className="mt-4" />
    </section>
  );
}

/** Answer-accuracy changes that made things worse. */
function Regressions({ family, pareto }: { family: HolmFamily; pareto: ParetoTable }) {
  const tests = regressions(family);
  return (
    <section aria-labelledby="regressions">
      <h2 id="regressions" className="text-title font-bold">
        Changes that cost accuracy
      </h2>
      <p className="mt-2 max-w-prose text-pencil">
        Each change is measured against the system it was made to.
      </p>
      <ul className="mt-5 space-y-3">
        {tests.map((test) => (
          <li key={test.compare} className="grid grid-cols-[1fr_auto] items-baseline gap-4">
            <span>
              <span className="font-semibold">{labelFor(test.b, pareto)}</span>
              <span className="block text-meta text-pencil">
                95% CI {pointsRange(test.diff_ci95)}, Holm p {pValue(test.p_holm)}
              </span>
            </span>
            <span
              className={cn(
                "font-semibold",
                outcome(test) === "loss" ? "text-loss" : "text-pencil",
              )}
            >
              {points(test.diff)} pts
              {outcome(test) === "flat" && (
                <span className="block text-right text-meta font-normal">not significant</span>
              )}
            </span>
          </li>
        ))}
      </ul>
      <Source runId={family.run_id} scope="dev split, all questions" className="mt-4" />
    </section>
  );
}

/** The families and the climb the Overview shows, or the error that prevents them. */
function prepare(families: HolmFamily[], runs: RunSummary[], pareto: ParetoTable) {
  try {
    const ablations = familyNamed(families, ABLATION_FAMILY);
    const router = familyNamed(families, ROUTER_FAMILY);
    return { ablations, router, rungs: buildClimb(ablations, runs, pareto) };
  } catch (error) {
    return error instanceof Error ? error : new Error(String(error));
  }
}

/** The Overview: what each change bought, and what did not pay off. */
export function Overview() {
  const runs = useRuns();
  const significance = useSignificance();
  const pareto = usePareto();
  const queries = [runs, significance, pareto];
  const failed = queries.find((q) => q.isError);

  const prepared = failed || !runs.data || !significance.data || !pareto.data
    ? null
    : prepare(significance.data, runs.data, pareto.data);

  let body: React.ReactNode;
  if (failed) {
    body = <ErrorState error={failed.error} onRetry={() => queries.forEach((q) => q.refetch())} />;
  } else if (!prepared || !pareto.data) {
    body = <Loading label="Reading the run artifacts" />;
  } else if (prepared instanceof Error) {
    body = <ErrorState error={prepared} />;
  } else {
    const { ablations, router, rungs } = prepared;
    body = (
      <>
        <p className="mt-4 max-w-prose text-lede text-pencil">
          Each row adds one change to the row above it. All {count(rungs[0]!.run.correct!.n)} dev
          questions are answered by the same generator and judged the same way; highlighted steps
          passed a paired test after Holm correction.
        </p>
        <div className="mt-10">
          <Climb rungs={rungs} />
          <Source runId={ablations.run_id} scope="dev split, all questions" className="mt-3" />
        </div>
        <div className="mt-16 grid gap-14 border-t border-rule pt-10 lg:grid-cols-2">
          <RouterResult family={router} pareto={pareto.data} />
          <Regressions family={ablations} pareto={pareto.data} />
        </div>
        <p className="mt-14 text-pencil">
          Every test, including retrieval metrics, is on the{" "}
          <Link href="/ablations" className="font-semibold text-pen underline underline-offset-4">
            Ablations
          </Link>{" "}
          page.
        </p>
      </>
    );
  }

  return (
    <article>
      <h1 className="text-display font-extrabold tracking-tight">
        What each change bought
      </h1>
      {body}
    </article>
  );
}
