import { cn } from "@/lib/utils";

/** Placeholder while data loads: the shape of what is coming, without fake numbers. */
export function Loading({ label, className }: { label: string; className?: string }) {
  return (
    <div role="status" className={cn("flex min-h-40 items-center text-pencil", className)}>
      <span className="mr-3 inline-block size-2 animate-pulse rounded-full bg-pen motion-reduce:animate-none" />
      {label}
    </div>
  );
}

/** A failed request: what went wrong and how to fix it, with a way to try again. */
export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className="max-w-prose border-l-2 border-loss py-1 pl-4">
      <p className="font-semibold">This section could not load.</p>
      <p className="mt-1 text-pencil">{message}</p>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="mt-3 font-semibold text-pen underline decoration-2 underline-offset-4"
        >
          Try again
        </button>
      )}
    </div>
  );
}

/** Nothing to show yet: say what would fill the space. */
export function Empty({ children }: { children: React.ReactNode }) {
  return <p className="max-w-prose border-l-2 border-rule py-1 pl-4 text-pencil">{children}</p>;
}
