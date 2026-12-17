"use client";

import { useState } from "react";

import { ParetoChart } from "@/components/pareto-chart";
import { Source } from "@/components/source";
import { ErrorState, Loading } from "@/components/states";
import { labelFor, outcome, ROUTER_FAMILY } from "@/lib/ablations";
import { usePareto, useSignificance } from "@/lib/api";
import type { HolmFamily, ParetoTable } from "@/lib/artifacts";
import { count, pct, points, pointsRange, pValue, usdPer1k } from "@/lib/format";
import { chartSystems, costChange, dominatedBy, frontierSteps, testsOn } from "@/lib/pareto";
import { cn } from "@/lib/utils";

/** The frontier read left to right: what each system adds and what it costs. */
function Steps({ table }: { table: ParetoTable }) {
  return (
    <section aria-labelledby="steps">
      <h2 id="steps" className="font-bold">
        Along the frontier
      </h2>
      <ol className="mt-3 space-y-3">
        {frontierSteps(table).map(({ system, from, gain, extraCost }) => (
          <li key={system.run} className="border-l-2 border-pen pl-3">
            <p className="font-semibold">{system.label}</p>
            {from === null || gain === null || extraCost === null ? (
              <p className="text-meta text-pencil">
                {pct(system.accuracy)} for {usdPer1k(system.cost_per_1k_usd)}
              </p>
            ) : (
              <p className="text-meta text-pencil">
                <span className="font-semibold text-ink">{points(gain)} pts</span> for{" "}
                {extraCost < 0.00005
                  ? "no extra cost"
                  : `${usdPer1k(extraCost)} more (${costChange(from.cost_per_1k_usd, system.cost_per_1k_usd)})`}
              </p>
            )}
          </li>
        ))}
      </ol>
    </section>
  );
}

/** Paired tests between systems of the table, on the same questions. */
function Tested({ family, table }: { family: HolmFamily; table: ParetoTable }) {
  const tests = testsOn(family, table);
  if (!tests.length) return null;
  return (
    <section aria-labelledby="tested">
      <h2 id="tested" className="font-bold">
        Is the last step real?
      </h2>
      <ul className="mt-3 space-y-3">
        {tests.map((test) => {
          const result = outcome(test);
          return (
            <li key={test.compare}>
              <p>
                {labelFor(test.b, table)} against {labelFor(test.a, table)}:{" "}
                <span className={cn("font-semibold", result === "gain" && "marker", result === "loss" && "text-loss")}>
                  {points(test.diff)} pts
                </span>
              </p>
              <p className="text-meta text-pencil">
                95% CI {pointsRange(test.diff_ci95)}, Holm p {pValue(test.p_holm)},{" "}
                {result === "flat" ? "not significant" : "significant"}
              </p>
            </li>
          );
        })}
      </ul>
      <Source runId={family.run_id} scope="paired tests" className="mt-3" />
    </section>
  );
}

/** Every system, with the numbers behind its dot. */
function SystemTable({
  table,
  active,
  onActive,
}: {
  table: ParetoTable;
  active: string | null;
  onActive: (run: string | null) => void;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[46rem] text-left">
        <caption className="sr-only">Every system: cost, accuracy, and whether it is on the frontier</caption>
        <thead className="text-meta text-pencil">
          <tr className="border-b border-rule">
            <th scope="col" className="py-2 pr-4 font-normal">System</th>
            <th scope="col" className="py-2 pr-4 text-right font-normal">Cost per 1,000</th>
            <th scope="col" className="py-2 pr-4 text-right font-normal">Accuracy</th>
            <th scope="col" className="py-2 pr-4 font-normal">95% CI</th>
            <th scope="col" className="py-2 pr-4 font-normal">Bounds</th>
            <th scope="col" className="py-2 font-normal">Frontier</th>
          </tr>
        </thead>
        <tbody>
          {table.systems.map((s) => {
            const beaten = dominatedBy(s, table);
            return (
              <tr
                key={s.run}
                tabIndex={0}
                onMouseEnter={() => onActive(s.run)}
                onMouseLeave={() => onActive(null)}
                onFocus={() => onActive(s.run)}
                onBlur={() => onActive(null)}
                className={cn("border-b border-rule/60 align-top", s.run === active && "bg-pen/5")}
              >
                <td className="py-2 pr-4">
                  <span className="font-semibold">{s.label}</span>
                  <span className="block font-mono text-[0.6875rem] text-pencil">{s.run}</span>
                </td>
                <td className="py-2 pr-4 text-right">{usdPer1k(s.cost_per_1k_usd)}</td>
                <td className="py-2 pr-4 text-right font-semibold">{pct(s.accuracy)}</td>
                <td className="py-2 pr-4 whitespace-nowrap text-pencil">
                  {pct(s.accuracy_ci95[0])} to {pct(s.accuracy_ci95[1])}
                </td>
                <td className="py-2 pr-4 whitespace-nowrap text-pencil">
                  {pct(s.accuracy_bounds[0])} to {pct(s.accuracy_bounds[1])}
                </td>
                <td className="py-2">
                  {s.frontier ? (
                    <span className="font-semibold text-pen">On the line</span>
                  ) : (
                    <span className="text-pencil">{beaten ? `Beaten by ${beaten.label}` : "Below"}</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** The Pareto page: answer accuracy against what it costs to get it. */
export function Pareto() {
  const pareto = usePareto();
  const significance = useSignificance();
  const [active, setActive] = useState<string | null>(null);

  let body: React.ReactNode;
  if (pareto.isError) {
    body = <ErrorState error={pareto.error} onRetry={() => pareto.refetch()} />;
  } else if (!pareto.data) {
    body = <Loading label="Reading the cost and accuracy table" />;
  } else {
    const table = pareto.data;
    const { offChart } = chartSystems(table);
    const scope = `${table.split} split${table.half ? `, ${table.half} half` : ""}, ${count(table.queries)} questions`;
    const router = significance.data?.find((f) => f.family === ROUTER_FAMILY);
    body = (
      <>
        <p className="mt-4 max-w-prose text-lede text-pencil">
          Each of the {table.systems.length} systems answered the same {count(table.queries)} questions. The
          pen line is the Pareto frontier: no other system is both cheaper and more accurate than
          one on it.
        </p>
        <div className="mt-10 grid gap-10 xl:grid-cols-[minmax(0,1fr)_15rem]">
          <figure>
            <ParetoChart table={table} active={active} onActive={setActive} />
            <figcaption className="mt-3 max-w-prose space-y-1 text-meta text-pencil">
              {offChart.map((s) => (
                <p key={s.run}>
                  Not drawn: {s.label}, {pct(s.accuracy)} for {usdPer1k(s.cost_per_1k_usd)}, too cheap
                  to fit on this axis.
                </p>
              ))}
              <p>
                Bars are 95% intervals, drawn for systems on the line; hover any dot for its own.
                Labels starting with + add one change to the system before them.
              </p>
              <Source runId={table.run_id} scope={scope} />
            </figcaption>
          </figure>
          <div className="space-y-10">
            <Steps table={table} />
            {router && <Tested family={router} table={table} />}
            {significance.isError && <ErrorState error={significance.error} onRetry={() => significance.refetch()} />}
          </div>
        </div>
        <section aria-labelledby="systems" className="mt-16">
          <h2 id="systems" className="text-title font-bold">
            Every system
          </h2>
          <p className="mt-2 max-w-prose text-pencil">
            Accuracy is judged, with a bootstrap 95% interval. Bounds count the answers the rules
            left to the judge as all wrong and as all right. Cost is the API list price; local
            models and search are not priced.
          </p>
          <div className="mt-5">
            <SystemTable table={table} active={active} onActive={setActive} />
          </div>
        </section>
      </>
    );
  }

  return (
    <article>
      <h1 className="text-display font-extrabold tracking-tight">What accuracy costs</h1>
      {body}
    </article>
  );
}
