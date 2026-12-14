/** Names and plain descriptions of the systems a question can be sent to. */

import type { SystemName } from "./ask.ts";

export const SYSTEMS: { name: SystemName; label: string }[] = [
  { name: "router", label: "Router" },
  { name: "hybrid", label: "Hybrid search" },
  { name: "agent", label: "Agent" },
  { name: "naive", label: "Naive RAG" },
];

/** What each question shape the router recognises is. */
export const SHAPES: Record<string, string> = {
  lookup: "a who, which or what question",
  comparison: "a comparison",
  temporal: "a question about time",
};

/** The four question types of MultiHop-RAG, as a reader would name them. */
export const QUESTION_TYPES: { type: string; label: string }[] = [
  { type: "inference_query", label: "Inference" },
  { type: "comparison_query", label: "Comparison" },
  { type: "temporal_query", label: "Temporal" },
  { type: "null_query", label: "No answer" },
];

/** How a recorded answer was scored. */
export const VERDICTS: Record<string, string> = {
  correct: "judged correct",
  wrong: "judged wrong",
  abstained: "an abstention on an answerable question",
  judge: "not yet judged",
};
