"use client";

import { useCallback, useSyncExternalStore } from "react";

const KEY = "demo-mode";
const listeners = new Set<() => void>();

function read(): boolean {
  try {
    return localStorage.getItem(KEY) !== "off";
  } catch {
    return true;
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  window.addEventListener("storage", listener);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", listener);
  };
}

/**
 * Demo mode serves recorded calls only, so nothing is spent; it is on until switched off,
 * and the choice is remembered in this browser.
 */
export function useDemoMode(): [boolean, (on: boolean) => void] {
  const on = useSyncExternalStore(subscribe, read, () => true);
  const set = useCallback((value: boolean) => {
    try {
      localStorage.setItem(KEY, value ? "on" : "off");
    } catch {
      // Storage unavailable: the choice lasts until the page reloads.
    }
    listeners.forEach((listener) => listener());
  }, []);
  return [on, set];
}
