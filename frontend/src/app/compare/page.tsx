import type { Metadata } from "next";
import { Suspense } from "react";

import { Compare } from "@/components/compare";
import { Loading } from "@/components/states";

export const metadata: Metadata = { title: "Compare" };

export default function ComparePage() {
  return (
    <Suspense fallback={<Loading label="Opening the comparison" />}>
      <Compare />
    </Suspense>
  );
}
