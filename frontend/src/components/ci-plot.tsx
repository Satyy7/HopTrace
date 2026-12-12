import type { Outcome } from "@/lib/ablations";
import { cn } from "@/lib/utils";

const STROKE: Record<Outcome, string> = {
  gain: "stroke-gain",
  loss: "stroke-loss",
  flat: "stroke-flat",
};
const FILL: Record<Outcome, string> = { gain: "fill-gain", loss: "fill-loss", flat: "fill-flat" };

/** An axis domain, in steps of five points, that holds zero and every interval. */
export function diffDomain(intervals: [number, number][]): [number, number] {
  const values = intervals.flat();
  const step = (v: number, round: (x: number) => number) => round(v * 20) / 20;
  return [
    Math.min(-0.05, step(Math.min(...values), Math.floor)),
    Math.max(0.05, step(Math.max(...values), Math.ceil)),
  ];
}

/**
 * One difference and its 95% interval on an axis centred on zero (no change). Colour
 * repeats what the row's text says: a gain, a loss, or no significant difference.
 */
export function CiPlot({
  diff,
  ci,
  domain,
  result,
  className,
}: {
  diff: number;
  ci: [number, number];
  domain: [number, number];
  result: Outcome;
  className?: string;
}) {
  const [low, high] = domain;
  const x = (v: number) => `${((v - low) / (high - low)) * 100}%`;
  return (
    <svg className={cn("h-6 w-full overflow-visible", className)} aria-hidden>
      <line x1={x(0)} x2={x(0)} y1="0" y2="100%" className="stroke-pencil" strokeWidth={1} />
      <line
        x1={x(ci[0])}
        x2={x(ci[1])}
        y1="50%"
        y2="50%"
        className={STROKE[result]}
        strokeWidth={2}
        strokeLinecap="round"
      />
      <circle cx={x(diff)} cy="50%" r={4.5} className={cn(FILL[result], "stroke-paper")} strokeWidth={2} />
    </svg>
  );
}

/** Axis labels for a `CiPlot` column: the ends of the domain and zero, in points. */
export function CiAxis({ domain }: { domain: [number, number] }) {
  const [low, high] = domain;
  const label = (v: number) => (v > 0 ? `+${Math.round(v * 100)}` : `\u2212${Math.round(-v * 100)}`);
  return (
    <div className="relative h-5 text-meta text-pencil" aria-hidden>
      <span className="absolute left-0">{label(low)}</span>
      <span className="absolute -translate-x-1/2" style={{ left: `${(-low / (high - low)) * 100}%` }}>
        0
      </span>
      <span className="absolute right-0">{label(high)}</span>
    </div>
  );
}
