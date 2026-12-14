"use client";

import { useEffect, useState } from "react";

import { labelFor } from "@/lib/ablations";
import type { QueryRow, SystemInfo } from "@/lib/api";
import type { ParetoTable } from "@/lib/artifacts";
import type { Passage, Step } from "@/lib/ask";
import { day, duration, usd } from "@/lib/format";
import { SHAPES, SYSTEMS, VERDICTS } from "@/lib/systems";
import type { AskState } from "@/lib/use-ask";
import { cn } from "@/lib/utils";

const TITLES: Record<Step["name"], string> = {
  route: "Route",
  decompose: "Split into searches",
  retrieve: "Retrieve passages",
  answer: "Answer",
};

const PREVIEW = 3;

/** The system a configuration belongs to, by name if it is one of those on offer. */
function targetName(config: string, systems: SystemInfo[], pareto: ParetoTable | undefined) {
  const system = systems.find((s) => s.config === config);
  const label = SYSTEMS.find((s) => s.name === system?.name)?.label;
  return label ?? labelFor(`${config}-judged`, pareto);
}

/** One passage: where it is from, and its text, clamped until opened. */
function PassageItem({ passage }: { passage: Passage }) {
  const [open, setOpen] = useState(false);
  return (
    <li className="grid grid-cols-[1.75rem_1fr] gap-x-2">
      <span className="text-meta text-pencil">{passage.rank}</span>
      <div>
        <p className="font-semibold">{passage.title}</p>
        <p className="text-meta text-pencil">
          {passage.source}, {day(passage.published_at)}
        </p>
        <button
          type="button"
          onClick={() => setOpen(!open)}
          aria-expanded={open}
          className={cn("mt-1 text-left text-pencil hover:text-ink", !open && "line-clamp-2")}
        >
          {passage.text}
        </button>
      </div>
    </li>
  );
}

/** A step's result, in the words a reader would use. */
function StepBody({
  step,
  systems,
  pareto,
}: {
  step: Step;
  systems: SystemInfo[];
  pareto: ParetoTable | undefined;
}) {
  const [all, setAll] = useState(false);
  switch (step.name) {
    case "route":
      return (
        <p>
          This is {SHAPES[step.data.shape] ?? step.data.shape}, so it goes to{" "}
          <span className="font-semibold">{targetName(step.data.config, systems, pareto)}</span>.
        </p>
      );
    case "decompose":
      return step.data.decompose_refused ? (
        <p className="text-loss">The provider refused this step: {step.data.decompose_refused}</p>
      ) : (
        <ul className="space-y-1">
          {step.data.queries.map((query) => (
            <li key={query} className="border-l-2 border-rule pl-3">
              {query}
            </li>
          ))}
        </ul>
      );
    case "retrieve": {
      const shown = all ? step.data.sources : step.data.sources.slice(0, PREVIEW);
      return (
        <div>
          <p className="text-pencil">
            Ranked {step.data.ranking.length} passages; the top {step.data.sources.length} went to
            the generator.
          </p>
          <ol className="mt-3 space-y-3">
            {shown.map((passage) => (
              <PassageItem key={passage.chunk_id} passage={passage} />
            ))}
          </ol>
          {step.data.sources.length > PREVIEW && (
            <button
              type="button"
              onClick={() => setAll(!all)}
              className="mt-3 font-semibold text-pen underline underline-offset-4"
            >
              {all ? `Show the top ${PREVIEW} only` : `Show all ${step.data.sources.length} passages`}
            </button>
          )}
        </div>
      );
    }
    case "answer":
      return (
        <div>
          <p className="text-title font-bold">{step.data.answer}</p>
          {step.data.abstained && (
            <p className="mt-1 text-pencil">
              The system declined: the passages did not hold enough evidence.
            </p>
          )}
          {step.data.answer_refused && (
            <p className="mt-1 text-loss">The provider refused this step: {step.data.answer_refused}</p>
          )}
          {step.data.answer_notes && (
            <details className="mt-3">
              <summary className="cursor-pointer font-semibold text-pen">
                Evidence notes the model wrote first
              </summary>
              <p className="mt-2 whitespace-pre-line text-pencil">{step.data.answer_notes}</p>
            </details>
          )}
        </div>
      );
  }
}

/** Seconds since `since`, counting up, so a slow provider still shows signs of life. */
function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(since);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <>{Math.max(0, Math.round((now - since) / 1000))} s so far</>;
}

/** One stage of the trace: a dot on the rail, its title, its time and cost, its body. */
function Stage({
  title,
  meta,
  pending,
  last,
  children,
}: {
  title: string;
  meta?: React.ReactNode;
  pending?: boolean;
  last?: boolean;
  children?: React.ReactNode;
}) {
  return (
    <li className="relative grid grid-cols-[1.5rem_1fr] gap-x-3 pb-8">
      {!last && <span aria-hidden className="absolute top-3 bottom-0 left-[0.6875rem] w-0.5 bg-pen/40" />}
      <span
        aria-hidden
        className={cn(
          "relative mt-1.5 size-3.5 justify-self-center rounded-full border-2 border-paper bg-pen",
          pending && "animate-pulse motion-reduce:animate-none",
        )}
      />
      <div className="min-w-0">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4">
          <h3 className={cn("font-bold", pending && "text-pencil")}>{title}</h3>
          {meta && <span className="text-meta text-pencil">{meta}</span>}
        </div>
        {children && <div className="mt-2">{children}</div>}
      </div>
    </li>
  );
}

/** How the stream ended when it did not end with an answer. */
function Failure({
  state,
  cost,
  onAskLive,
}: {
  state: AskState;
  cost: number | null;
  onAskLive: () => void;
}) {
  if (state.status === "stopped") {
    return (
      <p className="text-pencil">
        Stopped. A call already sent still finishes and is recorded in the cost ledger; nothing
        further is sent.
      </p>
    );
  }
  const failure = state.failure!;
  return (
    <div role="alert" className="border-l-2 border-loss pl-4">
      <p className="font-semibold">
        {failure.code === "not_recorded"
          ? "Demo mode only replays recorded questions, and this one is new."
          : "No answer this time."}
      </p>
      <p className="mt-1 text-pencil">
        {failure.code === "not_recorded"
          ? "Asked live, it goes to the providers and is paid for, within the daily limit."
          : failure.message}
      </p>
      {failure.code === "not_recorded" && (
        <button
          type="button"
          onClick={onAskLive}
          className="mt-3 rounded-md bg-pen px-4 py-1.5 font-semibold text-paper"
        >
          Ask it live{cost !== null && `, about ${usd(cost)}`}
        </button>
      )}
    </div>
  );
}

/** The reference answer and the evaluated verdict, for a recorded question. */
function Reference({ row, runId }: { row: QueryRow; runId: string }) {
  return (
    <div className="border-t border-rule pt-4">
      <p>
        <span className="text-pencil">Reference answer </span>
        <span className="font-semibold">{row.gold_answer}</span>
      </p>
      {row.answer !== null && row.verdict && (
        <p className="mt-1 text-meta text-pencil">
          In run <span className="font-mono text-[0.75rem] text-ink">{runId}</span> this system
          answered &ldquo;{row.answer}&rdquo;, {VERDICTS[row.verdict] ?? row.verdict}.
        </p>
      )}
    </div>
  );
}

/**
 * A question's trace: each finished step on a rail, the step in progress, then the totals
 * or what went wrong, and for a recorded question, the reference answer.
 */
export function AnswerTrace({
  state,
  systems,
  pareto,
  recorded,
  evaluatedRun,
  liveCost,
  onAskLive,
}: {
  state: AskState;
  systems: SystemInfo[];
  pareto: ParetoTable | undefined;
  recorded: QueryRow | null;
  evaluatedRun: string | null;
  liveCost: number | null;
  onAskLive: () => void;
}) {
  if (state.status === "idle") {
    return (
      <p className="border-l-2 border-rule py-1 pl-4 text-pencil">
        The answer appears here, with every step behind it: how the question was routed, what was
        searched, which passages were read, and what each step cost.
      </p>
    );
  }
  const ended = state.status !== "running";
  return (
    <section aria-live="polite" aria-busy={!ended}>
      <p className="text-meta text-pencil">Question</p>
      <p className="text-lede">{state.request!.question}</p>
      <ol className="mt-6">
        {state.steps.map((step, i) => (
          <Stage
            key={step.name}
            title={TITLES[step.name]}
            meta={`${duration(step.latency_ms)}, ${state.request!.replay && step.cost_usd > 0 ? "recorded at " : ""}${usd(step.cost_usd)}`}
            last={ended && i === state.steps.length - 1}
          >
            <StepBody step={step} systems={systems} pareto={pareto} />
          </Stage>
        ))}
        {!ended && (
          <Stage title="Working" meta={<Elapsed since={state.startedAt!} />} pending last />
        )}
      </ol>
      {state.status === "done" && state.totals && (
        <p className="text-meta text-pencil">
          {state.totals.replay
            ? `Replayed from recorded calls in ${duration(state.totals.latency_ms)} for $0; the first run cost ${usd(state.totals.cost_usd)}.`
            : `Answered in ${duration(state.totals.latency_ms)} for ${usd(state.totals.cost_usd)}.`}
        </p>
      )}
      {(state.status === "failed" || state.status === "stopped") && (
        <Failure state={state} cost={liveCost} onAskLive={onAskLive} />
      )}
      {state.status === "done" && recorded && evaluatedRun && (
        <div className="mt-6">
          <Reference row={recorded} runId={evaluatedRun} />
        </div>
      )}
    </section>
  );
}
