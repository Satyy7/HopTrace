"use client";

import { ErrorState, Loading } from "@/components/states";
import { type QueryDetail, useQuestion } from "@/lib/api";
import { evidenceOf } from "@/lib/compare";
import { day, usd } from "@/lib/format";
import { QUESTION_TYPES, SHAPES } from "@/lib/systems";
import { cn } from "@/lib/utils";

const VERDICT: Record<string, { label: string; className: string }> = {
  correct: { label: "Right", className: "text-gain" },
  wrong: { label: "Wrong", className: "text-loss" },
  abstained: { label: "Declined to answer", className: "text-loss" },
  judge: { label: "Not judged yet", className: "text-pencil" },
};

/**
 * The passages in a system's prompt, best first, one square each. A filled square holds
 * evidence and carries the number of the fact it holds.
 */
function EvidenceStrip({ detail }: { detail: QueryDetail }) {
  const { slots, missed } = evidenceOf(detail);
  if (!slots.length) return <p className="text-pencil">Answers without reading any passage.</p>;
  const ranked = detail.chunks.length;
  return (
    <div>
      <p className="text-meta text-pencil">Passages it read, best match first</p>
      <ol className="mt-1.5 flex flex-wrap gap-1">
        {slots.map((slot) => (
          <li
            key={slot.rank}
            aria-label={
              slot.facts.length
                ? `Passage ${slot.rank} holds fact ${slot.facts.join(" and ")}`
                : `Passage ${slot.rank} holds no evidence`
            }
            className={cn(
              "flex h-7 min-w-7 items-center justify-center rounded-sm border px-1 text-meta font-bold",
              slot.facts.length ? "border-pen bg-pen text-paper" : "border-rule bg-sheet",
            )}
          >
            {slot.facts.join(", ")}
          </li>
        ))}
      </ol>
      {detail.facts.length > 0 && (
        <p className="mt-2 text-meta">
          {missed.length === 0 ? (
            "Every fact reached the prompt."
          ) : (
            <>
              Missed{" "}
              {missed
                .map(
                  (m) =>
                    `fact ${m.fact} (${m.rank === null ? `not in the top ${ranked}` : `ranked ${m.rank}`})`,
                )
                .join(", ")}
              .
            </>
          )}
        </p>
      )}
    </div>
  );
}

/** A list of strings from a run's untyped details, or an empty one. */
function strings(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
}

/** One system's side: its answer and verdict, how it searched, and the evidence it read. */
function Side({ label, detail }: { label: string; detail: QueryDetail }) {
  const { query, details } = detail;
  const verdict = VERDICT[query.verdict ?? ""];
  const searches = strings(details.claims);
  const notes = typeof details.answer_notes === "string" ? details.answer_notes : null;
  const read = detail.chunks.filter((chunk) => chunk.in_prompt);
  return (
    <section aria-label={label} className="min-w-0 space-y-5 border-t-2 border-ink pt-3">
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-x-3">
          <h3 className="font-semibold">{label}</h3>
          <span className="text-meta text-pencil">{usd(query.cost_usd)}</span>
        </div>
        <p className="mt-2 text-title font-bold break-words">{query.answer ?? "No answer"}</p>
        {verdict && <p className={cn("font-semibold", verdict.className)}>{verdict.label}</p>}
      </div>
      <EvidenceStrip detail={detail} />
      {query.route && (
        <p className="text-pencil">Routed as {SHAPES[query.route] ?? query.route}.</p>
      )}
      {searches.length > 0 && (
        <div>
          <p className="text-meta text-pencil">Searches it wrote</p>
          <ul className="mt-1.5 space-y-1">
            {searches.map((search) => (
              <li key={search} className="border-l-2 border-rule pl-3">
                {search}
              </li>
            ))}
          </ul>
        </div>
      )}
      {notes && (
        <details>
          <summary className="cursor-pointer font-semibold text-pen">
            Evidence notes the model wrote first
          </summary>
          <p className="mt-2 whitespace-pre-line text-pencil">{notes}</p>
        </details>
      )}
      {read.length > 0 && (
        <details>
          <summary className="cursor-pointer font-semibold text-pen">
            The {read.length} passages
          </summary>
          <ol className="mt-2 space-y-2">
            {read.map((chunk) => (
              <li key={chunk.chunk_id} className="grid grid-cols-[1.5rem_1fr] text-meta">
                <span className="text-pencil">{chunk.rank}</span>
                <span>
                  <span className={cn(chunk.gold_facts.length > 0 && "font-semibold text-pen")}>
                    {chunk.title}
                  </span>
                  <span className="block text-pencil">
                    {chunk.source}, {day(chunk.published_at)}
                  </span>
                </span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </section>
  );
}

/** One question, its reference answer and evidence, and what each system made of it. */
export function SideBySide({
  qid,
  a,
  b,
}: {
  qid: string;
  a: { run: string; label: string };
  b: { run: string; label: string };
}) {
  const left = useQuestion(a.run, qid);
  const right = useQuestion(b.run, qid);
  const failed = [left, right].find((q) => q.isError);
  if (failed) {
    const retry = () => [left, right].forEach((q) => q.refetch());
    return <ErrorState error={failed.error} onRetry={retry} />;
  }
  if (!left.data || !right.data) return <Loading label="Reading both answers" />;

  const { query, facts } = left.data;
  const type = QUESTION_TYPES.find((t) => t.type === query.question_type)?.label;
  return (
    <div className="min-w-0">
      <h2 className="text-lede font-bold">{query.question}</h2>
      <p className="mt-3 flex flex-wrap gap-x-6">
        <span>
          <span className="text-pencil">Reference answer </span>
          <span className="font-semibold">{query.gold_answer}</span>
        </span>
        {type && (
          <span>
            <span className="text-pencil">Type </span>
            {type}
          </span>
        )}
      </p>
      {facts.length > 0 ? (
        <ol className="mt-4 space-y-2">
          {facts.map((fact) => (
            <li key={fact.index} className="grid grid-cols-[4rem_1fr] text-meta">
              <span className="font-bold text-pen">Fact {fact.index + 1}</span>
              <span>
                {fact.text}
                <span className="block text-pencil">
                  {fact.source}, {day(fact.published_at)}
                </span>
              </span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="mt-4 text-pencil">
          The corpus holds no evidence for this question, so declining is the right answer.
        </p>
      )}
      <div className="mt-8 grid gap-8 sm:grid-cols-2">
        <Side label={a.label} detail={left.data} />
        <Side label={b.label} detail={right.data} />
      </div>
    </div>
  );
}
