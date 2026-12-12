import type { Metadata } from "next";
import { IBM_Plex_Mono, Schibsted_Grotesk } from "next/font/google";

import "./globals.css";
import { Providers } from "@/app/providers";
import { Sidebar } from "@/components/sidebar";
import { THEME_SCRIPT } from "@/components/theme-toggle";

const sans = Schibsted_Grotesk({ subsets: ["latin"], variable: "--font-schibsted" });
const mono = IBM_Plex_Mono({ subsets: ["latin"], weight: ["400"], variable: "--font-plex-mono" });

export const metadata: Metadata = {
  title: { default: "HopTrace", template: "%s | HopTrace" },
  description: "Evaluation results of multi-hop RAG systems on MultiHop-RAG, and live questions.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning className={`${sans.variable} ${mono.variable}`}>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body className="min-h-screen font-sans text-body">
        <Providers>
          <Sidebar />
          <main className="px-5 py-10 md:ml-56 md:px-14 md:py-14">
            <div className="mx-auto max-w-5xl">{children}</div>
          </main>
        </Providers>
      </body>
    </html>
  );
}
