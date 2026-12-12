"use client";

import { Moon, Sun } from "lucide-react";

/** Read before first paint, so a stored choice of dark mode never flashes light. */
export const THEME_SCRIPT =
  "try{if(localStorage.getItem('theme')==='dark')document.documentElement.classList.add('dark')}catch(e){}";

/** Switch between the light pad (the default) and dark mode, and remember the choice. */
export function ThemeToggle() {
  const toggle = () => {
    const dark = document.documentElement.classList.toggle("dark");
    try {
      localStorage.setItem("theme", dark ? "dark" : "light");
    } catch {
      // Storage can be unavailable (private windows); the switch still works for this visit.
    }
  };
  return (
    <button
      type="button"
      onClick={toggle}
      className="inline-flex items-center gap-2 text-meta text-pencil hover:text-ink"
    >
      <Moon aria-hidden className="size-4 dark:hidden" />
      <Sun aria-hidden className="hidden size-4 dark:block" />
      <span className="dark:hidden">Dark mode</span>
      <span className="hidden dark:inline">Light mode</span>
    </button>
  );
}
