import assert from "node:assert/strict";
import { test } from "node:test";

import type { QueryDetail, QueryRow, SystemInfo } from "./api.ts";
import type { ParetoTable } from "./artifacts.ts";
import { choosePair, evidenceOf, pairUp, tally } from "./compare.ts";

function row(qid: string, verdict: string | null): QueryRow {
  return {
    qid,
    question: `Question ${qid}`,
    question_type: "inference_query",
    gold_answer: "Yes",
    answer: "Yes",
    verdict,
    decided_by: "rule",
    reason: null,
    evidence_complete: true,
    route: null,
    cost_usd: 0,
    latency_ms: null,
    error: verdict ? null : "timeout",
  };
}

test("questions are paired by id and sorted by who was right", () => {
  const a = [row("1", "correct"), row("2", "correct"), row("3", "wrong"), row("4", "abstained")];
  const b = [row("4", "wrong"), row("3", "correct"), row("2", "abstained"), row("1", "correct")];
  const pairs = pairUp(a, b);
  assert.deepEqual(pairs.map((p) => [p.a.qid, p.b.qid, p.bucket]), [
    ["1", "1", "both"],
    ["2", "2", "a_only"],
    ["3", "3", "b_only"],
    ["4", "4", "neither"],
  ]);
  assert.deepEqual(tally(pairs), { both: 1, a_only: 1, b_only: 1, neither: 1 });
});

test("a question that failed or is missing in either run is left out", () => {
  const a = [row("1", "correct"), row("2", null), row("3", "correct")];
  const b = [row("1", null), row("2", "correct")];
  assert.deepEqual(pairUp(a, b), []);
});

test("an answer still waiting for a verdict does not count as right", () => {
  assert.equal(pairUp([row("1", "judge")], [row("1", "correct")])[0]!.bucket, "b_only");
});

const TABLE = { systems: [{ run: "closed" }, { run: "naive" }, { run: "agent" }, { run: "notes" }] } as ParetoTable;
const SYSTEMS = [
  { name: "naive", evaluated_run: "naive" },
  { name: "agent", evaluated_run: "agent" },
] as SystemInfo[];

test("the link decides the pair; unknown runs fall back to the defaults", () => {
  assert.deepEqual(choosePair(TABLE, SYSTEMS, { a: "closed", b: "notes" }), ["closed", "notes"]);
  assert.deepEqual(choosePair(TABLE, SYSTEMS, { a: null, b: "gone" }), ["naive", "agent"]);
  assert.deepEqual(choosePair(TABLE, [], { a: null, b: null }), ["closed", "notes"]);
});

test("evidence is what reached the prompt; the rest is missed, with its rank if it has one", () => {
  const detail = {
    facts: [
      { index: 0, rank: 2 },
      { index: 1, rank: 14 },
      { index: 2, rank: null },
    ],
    chunks: [
      { rank: 1, in_prompt: true, gold_facts: [] },
      { rank: 2, in_prompt: true, gold_facts: [0] },
      { rank: 14, in_prompt: false, gold_facts: [1] },
    ],
  } as unknown as QueryDetail;
  assert.deepEqual(evidenceOf(detail), {
    slots: [{ rank: 1, facts: [] }, { rank: 2, facts: [1] }],
    missed: [{ fact: 2, rank: 14 }, { fact: 3, rank: null }],
  });
});
