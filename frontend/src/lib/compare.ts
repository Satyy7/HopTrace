/** Joins two runs question by question for the Compare page. */

import type { QueryDetail, QueryRow, SystemInfo } from "@/lib/api";
import type { ParetoTable } from "@/lib/artifacts";

/** Which of the two systems answered a question right. */
export type Bucket = "b_only" | "a_only" | "both" | "neither";

/** One question with both systems' rows. */
export interface Pair {
  a: QueryRow;
  b: QueryRow;
  bucket: Bucket;
}

function bucketOf(a: QueryRow, b: QueryRow): Bucket {
  if (a.verdict === "correct") return b.verdict === "correct" ? "both" : "a_only";
  return b.verdict === "correct" ? "b_only" : "neither";
}

/**
 * Pair the rows of two runs by question, in run `a`'s order. Questions without a verdict in
 * either run (an error) are left out, as in the paired tests.
 */
export function pairUp(rowsA: QueryRow[], rowsB: QueryRow[]): Pair[] {
  const byQid = new Map(rowsB.map((row) => [row.qid, row]));
  return rowsA.flatMap((a) => {
    const b = byQid.get(a.qid);
    return b && a.verdict && b.verdict ? [{ a, b, bucket: bucketOf(a, b) }] : [];
  });
}

/** How many questions fall in each bucket. */
export function tally(pairs: Pair[]): Record<Bucket, number> {
  const counts: Record<Bucket, number> = { b_only: 0, a_only: 0, both: 0, neither: 0 };
  for (const pair of pairs) counts[pair.bucket] += 1;
  return counts;
}

/**
 * The runs to compare: those asked for when the table has them, else naive RAG and the
 * agent, else the table's first and last systems.
 */
export function choosePair(
  table: ParetoTable,
  systems: SystemInfo[],
  asked: { a: string | null; b: string | null },
): [string, string] {
  const runs = table.systems.map((s) => s.run);
  const known = (run: string | null | undefined) => (run && runs.includes(run) ? run : null);
  const measured = (name: string) => known(systems.find((s) => s.name === name)?.evaluated_run);
  return [
    known(asked.a) ?? measured("naive") ?? runs[0]!,
    known(asked.b) ?? measured("agent") ?? runs.at(-1)!,
  ];
}

/** One passage slot of the prompt: its rank and the gold facts it holds, numbered from 1. */
export interface Slot {
  rank: number;
  facts: number[];
}

/** Where the evidence sat among the passages a system's prompt held. */
export interface Evidence {
  slots: Slot[];
  /** Facts that did not reach the prompt, with their rank if they were retrieved at all. */
  missed: { fact: number; rank: number | null }[];
}

/** Read the evidence a system was given for one question. */
export function evidenceOf(detail: QueryDetail): Evidence {
  const slots = detail.chunks
    .filter((chunk) => chunk.in_prompt)
    .map((chunk) => ({ rank: chunk.rank, facts: chunk.gold_facts.map((i) => i + 1) }));
  const given = new Set(slots.flatMap((slot) => slot.facts));
  const missed = detail.facts
    .filter((fact) => !given.has(fact.index + 1))
    .map((fact) => ({ fact: fact.index + 1, rank: fact.rank }));
  return { slots, missed };
}
