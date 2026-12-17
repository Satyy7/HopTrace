"use client";

import { ArrowLeftRight } from "lucide-react";
import { useRouter, useSearchParams } from "next/navigation";
import { useMemo, useState } from "react";

import { Chips } from "@/components/chips";
import { SideBySide } from "@/components/side-by-side";
import { Empty, ErrorState, Loading } from "@/components/states";
import { labelFor } from "@/lib/ablations";
import { useAllQuestions, useComparison, usePareto, useSystems } from "@/lib/api";
import type { Comparison, ParetoTable } from "@/lib/artifacts";
import { type Bucket, choosePair, type Pair, pairUp, tally } from "@/lib/compare";
import { count, pct, points, pointsRange, pValue } from "@/lib/format";
import { QUESTION_TYPES } from "@/lib/systems";
import { cn } from "@/lib/utils";

const SHOWN = 6;

/** Bar colours: blue where the second system wins, red where it loses. */
const FILL: Record<Bucket, string> = {
  b_only: "bg-gain",
  a_only: "bg-loss",
  both: "bg-flat/50",
  neither: "bg-flat",
};

const TYPES = [
  { value: "all", label: "All types" },
  ...QUESTION_TYPES.map((t) => ({ value: t.type, label: t.label })),
];

function SystemSelect({
  label,
  value,
  table,
  onChange,
}: {
  label: string;
  value: string;
  table: ParetoTable;
  onChange: (run: string) => void;
}) {
  return (
    <label className="min-w-0 flex-1">
      <span className="text-meta text-pencil">{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="mt-1 block w-full rounded-md border border-rule bg-sheet px-3 py-2 font-semibold"
      >
        {table.systems.map((s) => (
          <option key={s.run} value={s.run}>
            {s.label}
          </option>
        ))}
      </select>
    </label>
  );
}

/** The overall difference between the two systems, in one sentence and its test. */
function Headline({
  comparison,
  a,
  b,
}: {
  comparison: Comparison;
  a: string;
  b: string;
}) {
  const answers = comparison.answers;
  if (!answers) return null;
  return (
    <div>
      <p className="text-lede">
        {b} gets <span className="font-bold">{pct(answers.b)}</span> right and {a}{" "}
        <span className="font-bold">{pct(answers.a)}</span>, a difference of{" "}
        <span className="font-bold">{points(answers.diff)} pts</span>.
      </p>
      <p className="mt-1 text-meta text-pencil">
        95% CI {pointsRange(answers.diff_ci95)}, McNemar p {pValue(answers.mcnemar_p)} before
        correcting for multiple tests, {count(answers.n)} dev questions
      </p>
    </div>
  );
}

/** How the questions split between the two systems; picking a part filters the list. */
function Split({
  counts,
  labels,
  value,
  onChange,
}: {
  counts: Record<Bucket, number>;
  labels: Record<Bucket, string>;
  value: Bucket;
  onChange: (bucket: Bucket) => void;
}) {
  const buckets: Bucket[] = ["a_only", "both", "neither", "b_only"];
  return (
    <div>
      <div className="flex h-3 gap-0.5" aria-hidden>
        {buckets
          .filter((bucket) => counts[bucket] > 0)
          .map((bucket) => (
            <span
              key={bucket}
              className={cn("min-w-0.5 rounded-xs", FILL[bucket])}
              style={{ flexGrow: counts[bucket], flexBasis: 0 }}
            />
          ))}
      </div>
      <div
        role="radiogroup"
        aria-label="Who was right"
        className="mt-3 grid grid-cols-2 gap-2 lg:grid-cols-4"
      >
        {buckets.map((bucket) => (
          <button
            key={bucket}
            type="button"
            role="radio"
            aria-checked={bucket === value}
            onClick={() => onChange(bucket)}
            className={cn(
              "flex items-start gap-2 rounded-md border px-3 py-2 text-left",
              bucket === value ? "border-ink bg-sheet" : "border-rule hover:border-pencil",
            )}
          >
            <span aria-hidden className={cn("mt-2 size-2.5 shrink-0 rounded-xs", FILL[bucket])} />
            <span>
              <span className="block font-bold">{count(counts[bucket])}</span>
              <span className="block text-meta text-pencil">{labels[bucket]}</span>
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

/** A page of the questions left after filtering. */
function QuestionList({
  pairs,
  page,
  selected,
  onPage,
  onSelect,
}: {
  pairs: Pair[];
  page: number;
  selected: string;
  onPage: (page: number) => void;
  onSelect: (qid: string) => void;
}) {
  const start = page * SHOWN;
  const end = Math.min(start + SHOWN, pairs.length);
  const turn = "font-semibold text-pen underline underline-offset-4 disabled:text-faint disabled:no-underline";
  return (
    <div>
      <ul className="space-y-2">
        {pairs.slice(start, end).map(({ a }) => (
          <li key={a.qid}>
            <button
              type="button"
              aria-pressed={a.qid === selected}
              onClick={() => onSelect(a.qid)}
              className={cn(
                "w-full rounded-md border bg-sheet px-3 py-2 text-left text-meta",
                a.qid === selected ? "border-pen" : "border-rule hover:border-pencil",
              )}
            >
              <span className="line-clamp-3">{a.question}</span>
            </button>
          </li>
        ))}
      </ul>
      <div className="mt-3 flex items-center justify-between text-meta">
        <button type="button" disabled={page === 0} onClick={() => onPage(page - 1)} className={turn}>
          Previous
        </button>
        <span className="text-pencil">
          {count(start + 1)} to {count(end)} of {count(pairs.length)}
        </span>
        <button
          type="button"
          disabled={end >= pairs.length}
          onClick={() => onPage(page + 1)}
          className={turn}
        >
          Next
        </button>
      </div>
    </div>
  );
}

/** The Compare page: one question under two systems, side by side. */
export function Compare() {
  const router = useRouter();
  const params = useSearchParams();
  const pareto = usePareto();
  const systems = useSystems();
  const [bucket, setBucket] = useState<Bucket>("b_only");
  const [type, setType] = useState("all");
  const [page, setPage] = useState(0);

  const pair =
    pareto.data && systems.data
      ? choosePair(pareto.data, systems.data, { a: params.get("a"), b: params.get("b") })
      : null;
  const [a, b] = pair ?? [null, null];
  const rowsA = useAllQuestions(a);
  const rowsB = useAllQuestions(b);
  const routed = systems.data?.find((s) => s.name === "router")?.evaluated_run;
  const hasRouter = Boolean(routed && (a === routed || b === routed));
  const overall = useComparison(a, b);
  const heldOut = useComparison(hasRouter ? a : null, b, "held-out");
  const pairs = useMemo(
    () => (rowsA.data && rowsB.data ? pairUp(rowsA.data, rowsB.data) : null),
    [rowsA.data, rowsB.data],
  );

  /** Keep the choice in the address, so a comparison can be linked to. */
  const go = (next: { a: string; b: string; q?: string }) =>
    router.replace(`/compare?${new URLSearchParams(next)}`, { scroll: false });
  const choose = (nextA: string, nextB: string) => {
    setPage(0);
    go({ a: nextA, b: nextB });
  };

  const queries = [pareto, systems, rowsA, rowsB, overall, heldOut];
  const failed = queries.find((q) => q.isError);
  let body: React.ReactNode;
  if (failed) {
    const retry = () => queries.filter((q) => q.isError).forEach((q) => q.refetch());
    body = <ErrorState error={failed.error} onRetry={retry} />;
  } else if (!pareto.data || !a || !b) {
    body = <Loading label="Reading the list of systems" />;
  } else {
    const labelA = labelFor(a, pareto.data);
    const labelB = labelFor(b, pareto.data);
    let results: React.ReactNode;
    if (a === b) {
      results = <Empty>Both sides are {labelA}. Pick a different system on one side.</Empty>;
    } else if (!pairs) {
      results = <Loading label="Pairing the two runs question by question" />;
    } else {
      const ofType = pairs.filter((p) => type === "all" || p.a.question_type === type);
      const found = ofType.filter((p) => p.bucket === bucket);
      const asked = params.get("q");
      const selected = asked && pairs.some((p) => p.a.qid === asked) ? asked : found[0]?.a.qid;
      results = (
        <>
          {overall.data && <Headline comparison={overall.data} a={labelA} b={labelB} />}
          {hasRouter && heldOut.data?.answers && (
            <p className="mt-3 max-w-prose border-l-2 border-rule pl-4 text-pencil">
              The router&apos;s rules were written on half of these questions. On the other half the
              difference is {points(heldOut.data.answers.diff)} pts (95% CI{" "}
              {pointsRange(heldOut.data.answers.diff_ci95)}).
            </p>
          )}
          <Chips
            label="Question type"
            options={TYPES}
            value={type}
            onChange={(next) => {
              setType(next);
              setPage(0);
              go({ a, b });
            }}
            className="mt-8 mb-4"
          />
          <Split
            counts={tally(ofType)}
            labels={{
              a_only: `Only ${labelA} right`,
              both: "Both right",
              neither: "Neither right",
              b_only: `Only ${labelB} right`,
            }}
            value={bucket}
            onChange={(next) => {
              setBucket(next);
              setPage(0);
              go({ a, b });
            }}
          />
          <div className="mt-8 grid gap-10 lg:grid-cols-[17rem_minmax(0,1fr)]">
            {found.length ? (
              <QuestionList
                pairs={found}
                page={page}
                selected={selected ?? ""}
                onPage={setPage}
                onSelect={(qid) => go({ a, b, q: qid })}
              />
            ) : (
              <Empty>No question of this type falls here.</Empty>
            )}
            {selected && (
              <SideBySide
                qid={selected}
                a={{ run: a, label: labelA }}
                b={{ run: b, label: labelB }}
              />
            )}
          </div>
          <p className="mt-12 text-meta text-pencil">
            Sources <span className="font-mono text-[0.75rem] break-all text-ink">{a}</span> and{" "}
            <span className="font-mono text-[0.75rem] break-all text-ink">{b}</span>, dev split, all
            questions
          </p>
        </>
      );
    }
    body = (
      <>
        <div className="mt-8 flex max-w-2xl items-end gap-3">
          <SystemSelect
            label="First system"
            value={a}
            table={pareto.data}
            onChange={(run) => choose(run, run === b ? a : b)}
          />
          <button
            type="button"
            onClick={() => choose(b, a)}
            aria-label="Swap the two systems"
            className="rounded-md border border-rule bg-sheet p-2.5 text-pencil hover:border-pencil hover:text-ink"
          >
            <ArrowLeftRight className="size-4" aria-hidden />
          </button>
          <SystemSelect
            label="Second system"
            value={b}
            table={pareto.data}
            onChange={(run) => choose(run === a ? b : a, run)}
          />
        </div>
        <div className="mt-8">{results}</div>
      </>
    );
  }

  return (
    <article>
      <h1 className="text-display font-extrabold tracking-tight">Same question, two systems</h1>
      <p className="mt-4 max-w-prose text-lede text-pencil">
        See where one system wins and the other does not, and whether it was the evidence or the
        reading of it.
      </p>
      {body}
    </article>
  );
}
