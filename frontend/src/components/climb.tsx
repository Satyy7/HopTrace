"use client";

import { useLayoutEffect, useRef, useState } from "react";

import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { outcome, type Rung } from "@/lib/ablations";
import { count, pct, points, pointsRange, pValue } from "@/lib/format";
import { cn } from "@/lib/utils";

/** Where each rung's dot sits, relative to the figure. */
interface Anchor {
  x: number;
  y: number;
}

/** The plotting area, relative to the figure: where the gridlines run. */
interface Frame {
  left: number;
  width: number;
  top: number;
  bottom: number;
}

/** An axis domain in steps of five points that holds every interval. */
function domainOf(rungs: Rung[]): [number, number] {
  const lows = rungs.map((r) => r.run.correct!.ci95[0]);
  const highs = rungs.map((r) => r.run.correct!.ci95[1]);
  return [Math.floor(Math.min(...lows) * 20) / 20, Math.ceil(Math.max(...highs) * 20) / 20];
}

/** Every multiple of ten points between `low` and `high`. */
function tenths(low: number, high: number): number[] {
  const ticks: number[] = [];
  for (let t = Math.ceil(low * 10); t <= Math.floor(high * 10); t++) ticks.push(t / 10);
  return ticks;
}

/** A pen stroke through the anchors: S-curves from one rung down to the next. */
function tracePath(anchors: Anchor[]): string {
  return anchors
    .map((p, i) => {
      if (i === 0) return `M ${p.x} ${p.y}`;
      const prev = anchors[i - 1]!;
      const bend = (p.y - prev.y) / 2;
      return `C ${prev.x} ${prev.y + bend}, ${p.x} ${p.y - bend}, ${p.x} ${p.y}`;
    })
    .join(" ");
}

/**
 * Answer accuracy of each system in the climb, with its 95% interval, joined by the
 * measured trace. A step is highlighted when its gain survived the Holm correction.
 */
export function Climb({ rungs }: { rungs: Rung[] }) {
  const figure = useRef<HTMLDivElement>(null);
  const plots = useRef<(HTMLDivElement | null)[]>([]);
  const trace = useRef<SVGPathElement>(null);
  const [anchors, setAnchors] = useState<Anchor[]>([]);
  const [frame, setFrame] = useState<Frame | null>(null);
  const [length, setLength] = useState<number | null>(null);
  const [low, high] = domainOf(rungs);
  const scale = (v: number) => (v - low) / (high - low);
  const ticks = tenths(low, high);

  useLayoutEffect(() => {
    const measure = () => {
      const box = figure.current?.getBoundingClientRect();
      const cells = plots.current.map((cell) => cell!.getBoundingClientRect());
      if (!box || !cells.length) return;
      const first = cells[0]!;
      setFrame({
        left: first.left - box.left,
        width: first.width,
        top: first.top - box.top - 8,
        bottom: cells.at(-1)!.bottom - box.top + 8,
      });
      setAnchors(
        rungs.map((rung, i) => {
          const cell = cells[i]!;
          return {
            x: cell.left - box.left + scale(rung.run.correct!.mean) * cell.width,
            y: cell.top - box.top + cell.height / 2,
          };
        }),
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(figure.current!);
    return () => observer.disconnect();
    // The scale is derived from rungs, so rungs alone decide when to measure again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rungs]);

  useLayoutEffect(() => {
    if (trace.current && length === null && anchors.length) {
      setLength(trace.current.getTotalLength());
    }
  }, [anchors, length]);

  return (
    <div ref={figure} className="relative">
      <div className="grid grid-cols-[1fr_5rem_6.5rem] items-end gap-x-8 pb-2 text-meta text-pencil md:grid-cols-[13rem_1fr_5rem_6.5rem]">
        <span className="hidden md:block">System</span>
        <div className="relative col-span-3 h-5 md:col-span-1" aria-hidden>
          {ticks.map((t) => (
            <span
              key={t}
              className="absolute -translate-x-1/2"
              style={{ left: `${scale(t) * 100}%` }}
            >
              {Math.round(t * 100)}%
            </span>
          ))}
        </div>
        <span className="hidden text-right md:block">Accuracy</span>
        <span className="hidden text-right md:block">Change</span>
      </div>

      <svg className="pointer-events-none absolute inset-0 size-full overflow-visible" aria-hidden>
        {frame &&
          ticks.map((t) => (
            <line
              key={t}
              x1={frame.left + scale(t) * frame.width}
              x2={frame.left + scale(t) * frame.width}
              y1={frame.top}
              y2={frame.bottom}
              className="stroke-rule"
              strokeWidth={1}
            />
          ))}
        {anchors.length === rungs.length && (
          <path
            ref={trace}
            d={tracePath(anchors)}
            className={cn("fill-none stroke-pen", length !== null && "trace")}
            strokeWidth={2.5}
            strokeLinecap="round"
            style={{
              ["--trace-length" as string]: length ?? 0,
              opacity: length === null ? 0 : 1,
            }}
          />
        )}
      </svg>

      <ol className="relative">
        {rungs.map((rung, i) => {
          const correct = rung.run.correct!;
          const result = rung.test ? outcome(rung.test) : null;
          return (
            <li key={rung.run.run_id}>
              <Tooltip>
                <TooltipTrigger asChild>
                  <div
                    tabIndex={0}
                    className="grid grid-cols-[1fr_5rem_6.5rem] items-center gap-x-8 rounded-sm py-1 hover:bg-pen/5 focus-visible:bg-pen/5 md:grid-cols-[13rem_1fr_5rem_6.5rem]"
                  >
                    <span className="font-semibold">{rung.label}</span>
                    <div
                      ref={(el) => {
                        plots.current[i] = el;
                      }}
                      className="relative order-last col-span-3 h-10 md:order-none md:col-span-1"
                    >
                      <svg className="absolute inset-0 size-full overflow-visible" aria-hidden>
                        <line
                          x1={`${scale(correct.ci95[0]) * 100}%`}
                          x2={`${scale(correct.ci95[1]) * 100}%`}
                          y1="50%"
                          y2="50%"
                          className="stroke-faint"
                          strokeWidth={2}
                          strokeLinecap="round"
                        />
                        <circle
                          cx={`${scale(correct.mean) * 100}%`}
                          cy="50%"
                          r={6}
                          className="fill-pen stroke-paper"
                          strokeWidth={2}
                        />
                      </svg>
                    </div>
                    <span className="justify-self-end rounded-sm text-right text-lede font-bold max-md:bg-paper max-md:px-1">
                      {pct(correct.mean)}
                    </span>
                    <span className="justify-self-end rounded-sm text-right max-md:bg-paper max-md:px-1">
                      {!rung.test && <span className="text-pencil">Starting point</span>}
                      {rung.test && (
                        <>
                          <span
                            className={cn(
                              "font-semibold",
                              result === "gain" && "marker",
                              result === "loss" && "text-loss",
                              result === "flat" && "text-pencil",
                            )}
                          >
                            {points(rung.test.diff)} pts
                          </span>
                          {result === "flat" && (
                            <span className="block text-meta text-pencil">not significant</span>
                          )}
                        </>
                      )}
                    </span>
                  </div>
                </TooltipTrigger>
                <TooltipContent side="top" align="start">
                  <p className="font-semibold">{rung.label}</p>
                  <p className="mt-1 text-pencil">{rung.run.description}</p>
                  <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
                    <dt className="text-pencil">Accuracy</dt>
                    <dd>
                      {pct(correct.mean)} (95% CI {pct(correct.ci95[0])} to {pct(correct.ci95[1])}),{" "}
                      {count(correct.n)} questions
                    </dd>
                    {rung.test && (
                      <>
                        <dt className="text-pencil">Change</dt>
                        <dd>
                          {points(rung.test.diff)} pts (95% CI {pointsRange(rung.test.diff_ci95)})
                        </dd>
                        <dt className="text-pencil">Holm p</dt>
                        <dd>{pValue(rung.test.p_holm)}</dd>
                      </>
                    )}
                    <dt className="text-pencil">Run</dt>
                    <dd className="font-mono text-[0.75rem]">{rung.run.run_id}</dd>
                  </dl>
                </TooltipContent>
              </Tooltip>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
