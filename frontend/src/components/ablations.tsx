"use client";

import { useState } from "react";

import { AblationTable } from "@/components/ablation-table";
import { Source } from "@/components/source";
import { Empty, ErrorState, Loading } from "@/components/states";
import { ABLATION_FAMILY, byMetric, outcome } from "@/lib/ablations";
import { useSignificance } from "@/lib/api";
import type { HolmFamily } from "@/lib/artifacts";
import { count } from "@/lib/format";
import { cn } from "@/lib/utils";

/** What each family of tests asks, for the picker. */
const FAMILIES: Record<string, string> = {
  "dev-ablations-judged": "Every change, judged answers",
  "dev-ablations": "Every change, rule-scored answers",
  "router-held-out": "Router, held-out half",
};

/** The questions a family's tests ran on. */
function scopeOf(family: HolmFamily): string {
  const half = family.tests[0]?.half;
  return half ? `dev split, ${half} half` : "dev split, all questions";
}

/** Every declared family of tests, one table per metric, with a picker between families. */
export function Ablations() {
  const { data, error, isError, refetch } = useSignificance();
  const [chosen, setChosen] = useState(ABLATION_FAMILY);

  let body: React.ReactNode;
  if (isError) {
    body = <ErrorState error={error} onRetry={() => refetch()} />;
  } else if (!data) {
    body = <Loading label="Reading the significance tables" />;
  } else if (data.length === 0) {
    body = (
      <Empty>
        No significance tables yet. From backend/, run: uv run hoptrace holm
        ../configs/families/dev-ablations-judged.toml
      </Empty>
    );
  } else {
    const family = data.find((f) => f.family === chosen) ?? data[0]!;
    const significant = family.tests.filter((t) => outcome(t) !== "flat").length;
    const order = Object.keys(FAMILIES);
    const rank = (f: HolmFamily) => (order.includes(f.family) ? order.indexOf(f.family) : order.length);
    const families = [...data].sort((x, y) => rank(x) - rank(y));
    body = (
      <>
        <div role="radiogroup" aria-label="Family of tests" className="mt-8 flex flex-wrap gap-2">
          {families.map((f) => (
            <button
              key={f.family}
              type="button"
              role="radio"
              aria-checked={f.family === family.family}
              onClick={() => setChosen(f.family)}
              className={cn(
                "rounded-full border px-3.5 py-1 text-meta font-semibold",
                f.family === family.family
                  ? "border-ink bg-ink text-paper"
                  : "border-rule bg-sheet text-pencil hover:border-pencil hover:text-ink",
              )}
            >
              {FAMILIES[f.family] ?? f.family}
            </button>
          ))}
        </div>
        <p className="mt-6 max-w-prose text-pencil">
          {count(family.tests.length)} paired tests corrected together at α = {family.alpha};{" "}
          {count(significant)} remain significant. Open a row to see the two runs it compares.
        </p>
        <Source runId={family.run_id} scope={scopeOf(family)} className="mt-2" />
        <div className="mt-10">
          {byMetric(family).map(([metric, tests]) => (
            <AblationTable key={metric} metric={metric} tests={tests} />
          ))}
        </div>
      </>
    );
  }

  return (
    <article>
      <h1 className="text-display font-extrabold tracking-tight">Ablations</h1>
      <p className="mt-4 max-w-prose text-lede text-pencil">
        Each test compares a system with the one it changed, question by question. A difference
        counts only if it survives the Holm correction for every test in its family.
      </p>
      {body}
    </article>
  );
}
