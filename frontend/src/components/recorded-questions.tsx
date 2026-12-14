"use client";

import { useState } from "react";

import { Source } from "@/components/source";
import { ErrorState, Loading } from "@/components/states";
import { type QueryRow, useRunQuestions } from "@/lib/api";
import { QUESTION_TYPES } from "@/lib/systems";
import { cn } from "@/lib/utils";

const SHOWN = 4;

/**
 * Dev questions the evals answered, by type, from the chosen system's evaluated run. In
 * demo mode they replay for $0; picking one fills the question box.
 */
export function RecordedQuestions({
  runId,
  onPick,
}: {
  runId: string | null;
  onPick: (row: QueryRow) => void;
}) {
  const [type, setType] = useState(QUESTION_TYPES[0]!.type);
  const [page, setPage] = useState(0);
  const { data, error, isError, refetch } = useRunQuestions(runId, type);

  let list: React.ReactNode;
  if (!runId) list = <p className="text-pencil">This system has no evaluated run yet.</p>;
  else if (isError) list = <ErrorState error={error} onRetry={() => refetch()} />;
  else if (!data) list = <Loading label="Reading recorded questions" className="min-h-24" />;
  else {
    const pages = Math.max(1, Math.ceil(data.items.length / SHOWN));
    const items = data.items.slice((page % pages) * SHOWN, (page % pages) * SHOWN + SHOWN);
    list = (
      <>
        <ul className="space-y-2">
          {items.map((row) => (
            <li key={row.qid}>
              <button
                type="button"
                onClick={() => onPick(row)}
                className="w-full rounded-md border border-rule bg-sheet px-3 py-2 text-left text-meta hover:border-pen"
              >
                <span className="line-clamp-4">{row.question}</span>
              </button>
            </li>
          ))}
        </ul>
        {pages > 1 && (
          <button
            type="button"
            onClick={() => setPage(page + 1)}
            className="mt-3 text-meta font-semibold text-pen underline underline-offset-4"
          >
            Show four others
          </button>
        )}
        <Source runId={runId} scope="dev split" className="mt-3" />
      </>
    );
  }

  return (
    <aside aria-labelledby="recorded">
      <h2 id="recorded" className="text-title font-bold">
        Recorded questions
      </h2>
      <p className="mt-1 text-meta text-pencil">
        The evals answered every dev question, so these replay for $0 in demo mode.
      </p>
      <div role="radiogroup" aria-label="Question type" className="mt-4 flex flex-wrap gap-1.5">
        {QUESTION_TYPES.map((t) => (
          <button
            key={t.type}
            type="button"
            role="radio"
            aria-checked={t.type === type}
            onClick={() => {
              setType(t.type);
              setPage(0);
            }}
            className={cn(
              "rounded-full border px-3 py-0.5 text-meta font-semibold",
              t.type === type
                ? "border-ink bg-ink text-paper"
                : "border-rule text-pencil hover:border-pencil hover:text-ink",
            )}
          >
            {t.label}
          </button>
        ))}
      </div>
      <div className="mt-4">{list}</div>
    </aside>
  );
}
