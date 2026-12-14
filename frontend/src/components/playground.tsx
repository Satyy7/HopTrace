"use client";

import { useState } from "react";

import { AnswerTrace } from "@/components/answer-trace";
import { RecordedQuestions } from "@/components/recorded-questions";
import { type QueryRow, usePareto, useRuns, useSpend, useSystems } from "@/lib/api";
import type { SystemName } from "@/lib/ask";
import { useDemoMode } from "@/lib/demo-mode";
import { usd } from "@/lib/format";
import { SYSTEMS } from "@/lib/systems";
import { useAsk } from "@/lib/use-ask";
import { cn } from "@/lib/utils";

const MAX_QUESTION = 1000; // characters, as the API allows

/** Demo mode on or off, with what each costs. */
function DemoSwitch({ on, onChange, dailyLimit }: { on: boolean; onChange: (on: boolean) => void; dailyLimit: number | null }) {
  return (
    <label className="flex cursor-pointer items-start gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={on}
        onClick={() => onChange(!on)}
        className={cn(
          "relative mt-0.5 h-5 w-9 shrink-0 rounded-full transition-colors motion-reduce:transition-none",
          on ? "bg-pen" : "bg-rule",
        )}
      >
        <span
          aria-hidden
          className={cn(
            "absolute top-0.5 left-0.5 size-4 rounded-full bg-paper transition-transform motion-reduce:transition-none",
            on && "translate-x-4",
          )}
        />
      </button>
      <span className="text-meta">
        <span className="font-semibold">Demo mode</span>
        <span className="block text-pencil">
          {on
            ? "Recorded calls only: $0, for the questions the evals answered."
            : `Live: new questions are paid for, up to ${dailyLimit === null ? "a daily limit" : `${usd(dailyLimit)} a day`}.`}
        </span>
      </span>
    </label>
  );
}

/** The Playground: ask any system a question and watch each step arrive. */
export function Playground() {
  const [question, setQuestion] = useState("");
  const [system, setSystem] = useState<SystemName>("router");
  const [picked, setPicked] = useState<QueryRow | null>(null);
  const [demo, setDemo] = useDemoMode();
  const { state, ask, stop } = useAsk();
  const systems = useSystems();
  const runs = useRuns();
  const pareto = usePareto();
  const spend = useSpend();

  const info = systems.data?.find((s) => s.name === system);
  const evaluatedRun = info?.evaluated_run ?? null;
  const perThousand = runs.data?.find((r) => r.run_id === evaluatedRun)?.cost_per_1k_usd;
  const liveCost = perThousand == null ? null : perThousand / 1000;
  const running = state.status === "running";
  const trimmed = question.trim();
  const recorded =
    picked && state.request?.question === picked.question && state.request.system === system
      ? picked
      : null;

  const submit = (replay: boolean) => {
    if (!trimmed || trimmed.length > MAX_QUESTION) return;
    void ask({ question: trimmed, system, replay });
  };

  return (
    <article>
      <h1 className="text-display font-extrabold tracking-tight">Ask the systems</h1>
      <p className="mt-4 max-w-prose text-lede text-pencil">
        Write a question about the news articles in the corpus, or pick a recorded one. Each step
        appears as it finishes, with its time and cost.
      </p>

      <div className="mt-10 grid gap-12 lg:grid-cols-[minmax(0,1fr)_18rem]">
        <div className="min-w-0">
          <form
            onSubmit={(event) => {
              event.preventDefault();
              if (running) stop();
              else submit(demo);
            }}
          >
            <label htmlFor="question" className="sr-only">
              Question
            </label>
            <textarea
              id="question"
              value={question}
              maxLength={MAX_QUESTION}
              rows={3}
              onChange={(event) => {
                setQuestion(event.target.value);
                if (picked && event.target.value !== picked.question) setPicked(null);
              }}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !running) {
                  event.preventDefault();
                  submit(demo);
                }
              }}
              placeholder="Ask about the news articles in the corpus"
              className="w-full resize-y rounded-md border border-rule bg-sheet px-4 py-3 text-lede placeholder:text-faint focus-visible:border-pen"
            />

            <fieldset className="mt-4">
              <legend className="text-meta text-pencil">System</legend>
              <div role="radiogroup" className="mt-1.5 flex flex-wrap gap-1.5">
                {SYSTEMS.map((s) => (
                  <button
                    key={s.name}
                    type="button"
                    role="radio"
                    aria-checked={s.name === system}
                    onClick={() => setSystem(s.name)}
                    className={cn(
                      "rounded-full border px-3.5 py-1 text-meta font-semibold",
                      s.name === system
                        ? "border-ink bg-ink text-paper"
                        : "border-rule bg-sheet text-pencil hover:border-pencil hover:text-ink",
                    )}
                  >
                    {s.label}
                  </button>
                ))}
              </div>
              {info && <p className="mt-2 max-w-prose text-meta text-pencil">{info.description}</p>}
            </fieldset>

            <div className="mt-6 flex flex-wrap items-end justify-between gap-4">
              <DemoSwitch
                on={demo}
                onChange={setDemo}
                dailyLimit={spend.data?.live_daily_limit_usd ?? null}
              />
              <button
                type="submit"
                disabled={!running && !trimmed}
                className={cn(
                  "rounded-md px-6 py-2 font-semibold disabled:cursor-not-allowed disabled:opacity-40",
                  running ? "border border-ink text-ink" : "bg-pen text-paper",
                )}
              >
                {running ? "Stop" : "Ask"}
              </button>
            </div>
          </form>

          <div className="mt-12">
            <AnswerTrace
              state={state}
              systems={systems.data ?? []}
              pareto={pareto.data}
              recorded={recorded}
              evaluatedRun={evaluatedRun}
              liveCost={liveCost}
              onAskLive={() => {
                setDemo(false);
                if (state.request) void ask({ ...state.request, replay: false });
              }}
            />
          </div>
        </div>

        <RecordedQuestions
          runId={evaluatedRun}
          onPick={(row) => {
            setQuestion(row.question);
            setPicked(row);
          }}
        />
      </div>
    </article>
  );
}
