import type { NextConfig } from "next";

// The API and this web server both listen on the loopback address only (see the dev and
// start scripts). The web server forwards /api to the API, so the browser talks to one
// origin and the API needs no cross-origin permissions.
const apiUrl = process.env.HOPTRACE_API_URL ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  devIndicators: false,
  // Compression holds server-sent events back until a stream ends, and a loopback server
  // gains nothing from it.
  compress: false,
  // Stop `next dev` from writing AGENTS.md into the project.
  agentRules: false,
  experimental: { agentUpgrade: false },
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${apiUrl}/api/:path*` }];
  },
};

export default config;
