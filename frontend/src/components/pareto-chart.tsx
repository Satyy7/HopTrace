"use client";

import { useId, useLayoutEffect, useRef, useState } from "react";

import type { ParetoSystem, ParetoTable } from "@/lib/artifacts";
import { pct, points, usdPer1k } from "@/lib/format";
import {
  accuracyDomain,
  chartSystems,
  costDomain,
  dominatedBy,
  frontier,
  spreadLabels,
  staircase,
  ticks,
} from "@/lib/pareto";
import { cn } from "@/lib/utils";

const MARGIN = { top: 30, right: 16, bottom: 46, left: 46 };

/** The figure's width as laid out, or null before the first layout. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = ref.current!;
    const observer = new ResizeObserver(() => setWidth(element.clientWidth));
    observer.observe(element);
    setWidth(element.clientWidth);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/** How much less the better system costs, in words. */
function saving(system: ParetoSystem, better: ParetoSystem): string {
  const less = system.cost_per_1k_usd - better.cost_per_1k_usd;
  return less < 0.00005 ? "at the same cost" : `for ${usdPer1k(less)} less`;
}

/** What the reader sees on hovering a system: its numbers and why it is or is not on the line. */
function Card({ system, table }: { system: ParetoSystem; table: ParetoTable }) {
  const beaten = dominatedBy(system, table);
  return (
    <div className="w-64 rounded-md border border-rule bg-sheet px-3 py-2.5 text-meta shadow-[0_2px_10px_rgb(24_38_58/0.12)]">
      <p className="font-semibold text-body">{system.label}</p>
      <p className={cn("mt-0.5", system.frontier ? "text-pen" : "text-pencil")}>
        {system.frontier
          ? "On the frontier"
          : beaten
            ? `Beaten by ${beaten.label}: ${points(beaten.accuracy - system.accuracy)} pts ${saving(system, beaten)}`
            : "Below the frontier"}
      </p>
      <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
        <dt className="text-pencil">Accuracy</dt>
        <dd>
          {pct(system.accuracy)} ({pct(system.accuracy_ci95[0])} to {pct(system.accuracy_ci95[1])})
        </dd>
        <dt className="text-pencil">Bounds</dt>
        <dd>
          {pct(system.accuracy_bounds[0])} to {pct(system.accuracy_bounds[1])}
        </dd>
        <dt className="text-pencil">Cost</dt>
        <dd>{usdPer1k(system.cost_per_1k_usd)} per 1,000</dd>
        <dt className="text-pencil">Run</dt>
        <dd className="font-mono text-[0.6875rem] break-all">{system.run}</dd>
      </dl>
    </div>
  );
}

/**
 * Answer accuracy against API cost, one dot per system. The pen line is the frontier:
 * nothing is both cheaper and more accurate than a system on it. Systems in the hatched
 * region are beaten on both counts by a system on the line.
 */
export function ParetoChart({
  table,
  active,
  onActive,
}: {
  table: ParetoTable;
  active: string | null;
  onActive: (run: string | null) => void;
}) {
  const [ref, width] = useWidth();
  const hatch = useId();
  const { plotted } = chartSystems(table);
  const xDomain = costDomain(plotted);
  const yDomain = accuracyDomain(plotted);
  const height = width !== null && width < 640 ? 360 : 460;

  let figure: React.ReactNode = null;
  if (width !== null) {
    const right = width - MARGIN.right;
    const bottom = height - MARGIN.bottom;
    const x = (v: number) =>
      MARGIN.left + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * (right - MARGIN.left);
    const y = (v: number) =>
      bottom - ((v - yDomain[0]) / (yDomain[1] - yDomain[0])) * (bottom - MARGIN.top);
    const line = frontier(table).filter((s) => plotted.includes(s));
    const anchors = line.map((s) => ({ x: x(s.cost_per_1k_usd), y: y(s.accuracy) }));
    const stairs = staircase(anchors, right);
    // Labels sit to the left of every point on the line but the last, which is labelled above.
    const labelYs = spreadLabels(anchors.slice(0, -1).map((a) => a.y), 15);
    const focus = plotted.find((s) => s.run === active) ?? null;
    const drawn = [...plotted].sort((a, b) => Number(a.run === active) - Number(b.run === active));

    figure = (
      <>
        <svg
          width={width}
          height={height}
          role="img"
          aria-label="Answer accuracy against API cost per 1,000 questions; the table below lists every system."
          className="block overflow-visible"
          onMouseLeave={() => onActive(null)}
        >
          <defs>
            <pattern id={hatch} width={7} height={7} patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1={0} y1={0} x2={0} y2={7} className="stroke-rule" strokeWidth={1.25} />
            </pattern>
          </defs>

          {ticks(yDomain, 0.05).map((t) => (
            <g key={`y${t}`}>
              <line x1={MARGIN.left} x2={right} y1={y(t)} y2={y(t)} className="stroke-rule" strokeWidth={1} />
              <text x={MARGIN.left - 8} y={y(t)} dy="0.32em" textAnchor="end" className="fill-pencil text-meta">
                {Math.round(t * 100)}%
              </text>
            </g>
          ))}
          {ticks(xDomain, 0.01).map((t) => (
            <g key={`x${t}`}>
              <line x1={x(t)} x2={x(t)} y1={MARGIN.top} y2={bottom} className="stroke-rule" strokeWidth={1} />
              <text x={x(t)} y={bottom + 18} textAnchor="middle" className="fill-pencil text-meta">
                ${t.toFixed(2)}
              </text>
            </g>
          ))}
          <text x={0} y={12} className="fill-pencil text-meta">
            Answer accuracy
          </text>
          <text x={right} y={height - 4} textAnchor="end" className="fill-pencil text-meta">
            API cost per 1,000 questions
          </text>

          {anchors.length > 0 && (
            <>
              <path d={`${stairs} V ${bottom} H ${anchors[0]!.x} Z`} fill={`url(#${hatch})`} />
              <text x={right - 8} y={bottom - 10} textAnchor="end" className="fill-pencil text-meta">
                Beaten on cost and accuracy
              </text>
              <path
                d={stairs}
                pathLength={1}
                className="trace fill-none stroke-pen"
                strokeWidth={2.5}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            </>
          )}

          {drawn.map((s) => {
            const cx = x(s.cost_per_1k_usd);
            const isActive = s.run === active;
            return (
              <g key={s.run}>
                {(s.frontier || isActive) && (
                  <line
                    x1={cx}
                    x2={cx}
                    y1={y(s.accuracy_ci95[0])}
                    y2={y(s.accuracy_ci95[1])}
                    className={isActive ? "stroke-pencil" : "stroke-faint"}
                    strokeWidth={2}
                    strokeLinecap="round"
                  />
                )}
                <circle
                  cx={cx}
                  cy={y(s.accuracy)}
                  r={s.frontier ? 6 : 5}
                  className={cn(
                    s.frontier ? "fill-pen stroke-paper" : "fill-sheet stroke-pencil",
                    isActive && "stroke-ink",
                  )}
                  strokeWidth={s.frontier ? 2 : 1.75}
                />
              </g>
            );
          })}

          {line.map((s, i) => {
            const last = i === line.length - 1;
            return (
              <text
                key={s.run}
                x={x(s.cost_per_1k_usd) + (last ? 0 : -12)}
                y={last ? y(s.accuracy) - 14 : labelYs[i]!}
                dy={last ? 0 : "0.32em"}
                textAnchor={last ? "middle" : "end"}
                className="pointer-events-none fill-ink stroke-paper text-meta font-semibold [paint-order:stroke]"
                strokeWidth={4}
                strokeLinejoin="round"
              >
                {s.label}
              </text>
            );
          })}

          {plotted.map((s) => (
            <circle
              key={s.run}
              cx={x(s.cost_per_1k_usd)}
              cy={y(s.accuracy)}
              r={13}
              className="fill-transparent"
              onMouseEnter={() => onActive(s.run)}
            />
          ))}
        </svg>
        {focus && (
          <div
            className="pointer-events-none absolute z-10"
            style={{
              top: Math.min(Math.max(y(focus.accuracy) - 70, 0), height - 170),
              ...(x(focus.cost_per_1k_usd) > width * 0.55
                ? { right: width - x(focus.cost_per_1k_usd) + 16 }
                : { left: x(focus.cost_per_1k_usd) + 16 }),
            }}
          >
            <Card system={focus} table={table} />
          </div>
        )}
      </>
    );
  }

  return (
    <div ref={ref} className="relative" style={{ height }}>
      {figure}
    </div>
  );
}
