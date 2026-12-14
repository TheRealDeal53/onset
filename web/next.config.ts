import type { NextConfig } from "next";

// GitHub Pages build (ONSET_PAGES_BASE=/onset): a static export served under the repo's path.
// Static export doesn't support Cache Components or Partial Prefetching, so they're off there.
const pagesBase = process.env.ONSET_PAGES_BASE;

const nextConfig: NextConfig = pagesBase
  ? {
      output: "export",
      basePath: pagesBase,
      trailingSlash: true,
      env: { NEXT_PUBLIC_BASE_PATH: pagesBase },
      turbopack: { rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } } },
    }
  : {
      cacheComponents: true,
      partialPrefetching: true,
      turbopack: { rules: { "*.css": { loaders: ["@tailwindcss/turbopack"], as: "*.css" } } },
    };

export default nextConfig;
