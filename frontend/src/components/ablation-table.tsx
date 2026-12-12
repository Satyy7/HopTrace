"use client";

import { ChevronRight } from "lucide-react";
import { Fragment, useState } from "react";

import { CiAxis, CiPlot, diffDomain } from "@/components/ci-plot";
import { METRICS, outcome, type Outcome } from "@/lib/ablations";
import type { HolmTest } from "@/lib/artifacts";
import { points, pointsRange, pValue } from "@/lib/format";
import { cn } from "@/lib/utils";

const RESULT: Record<Outcome, string> = {
  gain: "Better",
  loss: "Worse",
  flat: "No significant difference",
};

/**
 * A test's label without the metric, which the table's heading already names, in
 * sentence case unless it starts with an identifier such as "rag-v2".
 */
function changeName(label: string): string {
  const name = label.replace(/ \((answers|retrieval)\)$/, "");
  const first = name.split(" ")[0] ?? "";
  return /[\d-]/.test(first) ? name : name.charAt(0).toUpperCase() + name.slice(1);
}

/**
 * The tests of one metric: each change, its difference with a 95% interval, the
 * Holm-corrected p-value and what that means. A row opens to show the runs compared.
 */
export function AblationTable({ metric, tests }: { metric: string; tests: HolmTest[] }) {
  const [open, setOpen] = useState<string | null>(null);
  const domain = diffDomain(tests.map((t) => t.diff_ci95));
  return (
    <section aria-labelledby={`metric-${metric}`} className="mt-12 first:mt-0">
      <h2 id={`metric-${metric}`} className="text-title font-bold">
        {METRICS[metric] ?? metric}
      </h2>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[46rem] border-collapse text-left">
          <thead className="text-meta text-pencil">
            <tr className="border-b border-ink">
              <th scope="col" className="py-2 pr-4 font-normal">
                Change
              </th>
              <th scope="col" className="w-24 py-2 pr-4 text-right font-normal">
                Difference
              </th>
              <th scope="col" className="w-72 py-2 pr-6 font-normal">
                <span className="sr-only">95% interval of the difference, in points</span>
                <CiAxis domain={domain} />
              </th>
              <th scope="col" className="w-20 py-2 pr-4 text-right font-normal">
                Holm p
              </th>
              <th scope="col" className="w-52 py-2 font-normal">
                Result
              </th>
            </tr>
          </thead>
          <tbody>
            {tests.map((test) => {
              const result = outcome(test);
              const isOpen = open === test.compare;
              return (
                <Fragment key={test.compare}>
                  <tr className="border-b border-rule align-middle">
                    <th scope="row" className="py-2.5 pr-4 font-semibold">
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setOpen(isOpen ? null : test.compare)}
                        className="flex items-center gap-1.5 text-left"
                      >
                        <ChevronRight
                          aria-hidden
                          className={cn(
                            "size-4 shrink-0 text-pencil transition-transform motion-reduce:transition-none",
                            isOpen && "rotate-90",
                          )}
                        />
                        {changeName(test.label)}
                      </button>
                    </th>
                    <td className="py-2.5 pr-4 text-right font-semibold">
                      {points(test.diff)}
                    </td>
                    <td className="py-2.5 pr-6">
                      <CiPlot diff={test.diff} ci={test.diff_ci95} domain={domain} result={result} />
                    </td>
                    <td className="py-2.5 pr-4 text-right">{pValue(test.p_holm)}</td>
                    <td className="py-2.5">
                      <span
                        className={cn(
                          result === "gain" && "marker font-semibold",
                          result === "loss" && "font-semibold text-loss",
                          result === "flat" && "text-pencil",
                        )}
                      >
                        {RESULT[result]}
                      </span>
                    </td>
                  </tr>
                  {isOpen && (
                    <tr className="border-b border-rule bg-sheet/70">
                      <td colSpan={5} className="px-6 py-3 text-meta">
                        <dl className="grid grid-cols-[7rem_1fr] gap-y-1">
                          <dt className="text-pencil">Before</dt>
                          <dd className="font-mono text-[0.75rem]">{test.a}</dd>
                          <dt className="text-pencil">After</dt>
                          <dd className="font-mono text-[0.75rem]">{test.b}</dd>
                          <dt className="text-pencil">95% interval</dt>
                          <dd>{pointsRange(test.diff_ci95)} points</dd>
                          <dt className="text-pencil">Uncorrected p</dt>
                          <dd>{pValue(test.p)}</dd>
                          <dt className="text-pencil">Comparison</dt>
                          <dd className="font-mono text-[0.75rem]">{test.compare}</dd>
                        </dl>
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
