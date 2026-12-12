import type { Metadata } from "next";

import { Ablations } from "@/components/ablations";

export const metadata: Metadata = { title: "Ablations" };

export default function AblationsPage() {
  return <Ablations />;
}
