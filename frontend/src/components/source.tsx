import { cn } from "@/lib/utils";

/** Where a figure's numbers come from: the run artifact and the questions it covers. */
export function Source({
  runId,
  scope,
  className,
}: {
  runId: string;
  scope: string;
  className?: string;
}) {
  return (
    <p className={cn("text-meta text-pencil", className)}>
      Source <span className="font-mono text-[0.75rem] text-ink">{runId}</span>, {scope}
    </p>
  );
}
