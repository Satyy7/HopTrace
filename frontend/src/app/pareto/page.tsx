import type { Metadata } from "next";

import { Pareto } from "@/components/pareto";

export const metadata: Metadata = { title: "Cost and accuracy" };

export default function ParetoPage() {
  return <Pareto />;
}
