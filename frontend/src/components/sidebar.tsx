"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { ThemeToggle } from "@/components/theme-toggle";
import { useSpend } from "@/lib/api";
import { usd } from "@/lib/format";
import { cn } from "@/lib/utils";

const PAGES = [
  { href: "/", label: "Overview" },
  { href: "/ablations", label: "Ablations" },
  { href: "/pareto", label: "Cost and accuracy" },
  { href: "/compare", label: "Compare" },
  { href: "/playground", label: "Playground" },
];

/** Three hops between documents: the mark beside the name. */
function HopMark() {
  return (
    <svg viewBox="0 0 40 20" className="h-5 w-10" aria-hidden>
      <path
        d="M4 16 Q 11 2, 18 16 Q 25 4, 33 16"
        className="fill-none stroke-pen"
        strokeWidth={2}
        strokeLinecap="round"
      />
      {[4, 18, 33].map((x) => (
        <circle key={x} cx={x} cy={16} r={3} className="fill-ink stroke-paper" strokeWidth={1.5} />
      ))}
    </svg>
  );
}

/** Money spent against the hard stop, and live questions against today's limit. */
function SpendMeter() {
  const { data, isError } = useSpend();
  if (isError) return <p className="text-meta text-loss">API not answering</p>;
  if (!data) return <p className="text-meta text-pencil">Reading the cost ledger</p>;
  const share = Math.min(1, data.total_usd / data.hard_stop_usd);
  return (
    <div className="text-meta">
      <p>
        <span className="font-semibold">{usd(data.total_usd)}</span>
        <span className="text-pencil"> spent of {usd(data.hard_stop_usd)}</span>
      </p>
      <div
        className="mt-1.5 h-1 rounded-full bg-rule"
        role="meter"
        aria-label="Total spend against the hard stop"
        aria-valuenow={data.total_usd}
        aria-valuemin={0}
        aria-valuemax={data.hard_stop_usd}
      >
        <div className="h-full rounded-full bg-pen" style={{ width: `${share * 100}%` }} />
      </div>
      <p className="mt-2 text-pencil">
        Live questions today: {usd(data.live_today_usd)} of {usd(data.live_daily_limit_usd)}
      </p>
    </div>
  );
}

/** Site navigation: a rail on wide screens, a bar across the top on narrow ones. */
export function Sidebar() {
  const path = usePathname();
  return (
    <header className="border-b border-rule bg-sheet md:fixed md:inset-y-0 md:left-0 md:flex md:w-56 md:flex-col md:border-r md:border-b-0">
      <div className="flex items-center justify-between px-5 py-4 md:block md:px-6 md:pt-7">
        <Link href="/" className="flex items-center gap-2 text-title font-extrabold tracking-tight">
          <HopMark />
          HopTrace
        </Link>
        <div className="md:hidden">
          <ThemeToggle />
        </div>
        <p className="hidden pt-2 text-meta text-pencil md:block">
          Multi-hop questions over news, measured.
        </p>
      </div>
      <nav aria-label="Pages" className="px-3 pb-3 md:mt-6 md:pb-0">
        <ul className="flex flex-wrap gap-1 md:flex-col">
          {PAGES.map((page) => {
            const active = page.href === "/" ? path === "/" : path.startsWith(page.href);
            return (
              <li key={page.href}>
                <Link
                  href={page.href}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "block rounded-sm border-l-2 px-3 py-1.5 font-semibold whitespace-nowrap",
                    active
                      ? "border-pen text-ink"
                      : "border-transparent text-pencil hover:text-ink",
                  )}
                >
                  {page.label}
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
      <div className="hidden space-y-5 px-6 pb-7 md:mt-auto md:block">
        <SpendMeter />
        <ThemeToggle />
      </div>
    </header>
  );
}
