"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useReducer, useRef } from "react";

import { type AskFailure, type AskRequest, type Step, streamAsk, type Totals } from "@/lib/ask";

/** One question's progress: the steps so far and how it ended, if it has. */
export interface AskState {
  status: "idle" | "running" | "done" | "failed" | "stopped";
  request: AskRequest | null;
  /** When the question was sent, in milliseconds since the epoch. */
  startedAt: number | null;
  steps: Step[];
  totals: Totals | null;
  failure: AskFailure | null;
}

type Action =
  | { type: "start"; request: AskRequest; startedAt: number }
  | { type: "step"; step: Step }
  | { type: "done"; totals: Totals }
  | { type: "failed"; failure: AskFailure }
  | { type: "stopped" };

const IDLE: AskState = {
  status: "idle",
  request: null,
  startedAt: null,
  steps: [],
  totals: null,
  failure: null,
};

function reduce(state: AskState, action: Action): AskState {
  switch (action.type) {
    case "start":
      return { ...IDLE, status: "running", request: action.request, startedAt: action.startedAt };
    case "step":
      return { ...state, steps: [...state.steps, action.step] };
    case "done":
      return { ...state, status: "done", totals: action.totals };
    case "failed":
      return { ...state, status: "failed", failure: action.failure };
    case "stopped":
      return { ...state, status: "stopped" };
  }
}

/** Ask questions one at a time; a new question or `stop` closes the previous stream. */
export function useAsk() {
  const [state, dispatch] = useReducer(reduce, IDLE);
  const controller = useRef<AbortController | null>(null);
  const queryClient = useQueryClient();

  const stop = useCallback(() => {
    if (!controller.current) return;
    controller.current.abort();
    controller.current = null;
    dispatch({ type: "stopped" });
  }, []);

  const ask = useCallback(
    async (request: AskRequest) => {
      controller.current?.abort();
      const current = new AbortController();
      controller.current = current;
      dispatch({ type: "start", request, startedAt: Date.now() });
      try {
        for await (const event of streamAsk(request, current.signal)) {
          if (event.kind === "step") dispatch({ type: "step", step: event.step });
          else if (event.kind === "done") dispatch({ type: "done", totals: event.totals });
          else dispatch({ type: "failed", failure: event.failure });
        }
      } catch (error) {
        if (!current.signal.aborted) {
          const message = error instanceof Error ? error.message : String(error);
          dispatch({ type: "failed", failure: { code: "request", message } });
        }
      } finally {
        if (controller.current === current) controller.current = null;
        // Spend may have changed, live or not: the sidebar meter reads it again.
        void queryClient.invalidateQueries({ queryKey: ["spend"] });
      }
    },
    [queryClient],
  );

  useEffect(() => () => controller.current?.abort(), []);

  return { state, ask, stop };
}
