import { cn } from "@/lib/utils";

/** A row of choices of which exactly one is on. */
export function Chips<T extends string>({
  label,
  options,
  value,
  onChange,
  className,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (value: T) => void;
  className?: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className={cn("flex flex-wrap gap-1.5", className)}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={option.value === value}
          onClick={() => onChange(option.value)}
          className={cn(
            "rounded-full border px-3 py-0.5 text-meta font-semibold",
            option.value === value
              ? "border-ink bg-ink text-paper"
              : "border-rule text-pencil hover:border-pencil hover:text-ink",
          )}
        >
          {option.label}
        </button>
      ))}
    </div>
  );
}
