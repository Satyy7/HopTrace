/** Number formats shared by every page. */

/** A fraction as a percentage with one decimal: 0.8547 becomes "85.5%". */
export function pct(fraction: number): string {
  return `${(fraction * 100).toFixed(1)}%`;
}

/** A difference of fractions in percentage points, always signed: "+1.1", "−3.3". */
export function points(diff: number): string {
  const value = (diff * 100).toFixed(1);
  if (value === "0.0" || value === "-0.0") return "0.0";
  return diff > 0 ? `+${value}` : `−${value.slice(1)}`;
}

/** An interval in percentage points: "−0.9 to +3.0". */
export function pointsRange([low, high]: [number, number]): string {
  return `${points(low)} to ${points(high)}`;
}

/** A p-value with two significant digits, or "< 0.001". */
export function pValue(p: number): string {
  if (p < 0.001) return "< 0.001";
  return p >= 0.995 ? "1.00" : p.toPrecision(2);
}

/** Dollars with enough decimals to show sub-cent amounts. */
export function usd(amount: number): string {
  if (amount === 0) return "$0";
  if (amount < 0.01) return `$${amount.toPrecision(2)}`;
  return `$${amount.toFixed(2)}`;
}

/** A count with thousands separators. */
export function count(n: number): string {
  return n.toLocaleString("en-US");
}

/** A duration: milliseconds below a second, else seconds with one decimal. */
export function duration(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

/** A publication date as "4 Oct 2023". */
export function day(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** A cost per 1,000 questions, to a hundredth of a cent: "$0.0874". */
export function usdPer1k(amount: number): string {
  return `$${amount.toFixed(4)}`;
}
