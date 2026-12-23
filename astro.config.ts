import { defineConfig, fontProviders } from "astro/config";
import tailwindcss from "@tailwindcss/vite";
import icon from "astro-icon";
import mdx from "@astrojs/mdx";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";

import react from "@astrojs/react";

import astroExpressiveCode from "astro-expressive-code";

// https://astro.build/config
export default defineConfig({
  // GitHub Pages project site. Override with SITE / BASE_PATH when deploying elsewhere.
  site: process.env.SITE ?? "https://zzxzzk115.github.io",
  base: process.env.BASE_PATH ?? "/pixelwise-viewpoint-warping-project-page",
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [rehypeKatex],
  },
  vite: {
    plugins: [tailwindcss()],
    // The build time, logged by the demo's diagnostics to tell which version a device runs.
    define: { __BUILD_TIME__: JSON.stringify(new Date().toISOString().slice(0, 16).replace("T", " ")) },
    // Prebundle the island dependencies at dev-server start. Discovered later, they trigger a
    // re-optimization and the islands fail to hydrate with "504 Outdated Optimize Dep".
    optimizeDeps: {
      include: ["react-compare-slider", "react", "react-dom", "react-dom/client"],
    },
  },
  integrations: [
    icon(),
    astroExpressiveCode({
      styleOverrides: {
        borderRadius: "0.75rem",
        borderWidth: "1px",
        borderColor: ({ theme }) => `var(--color-zinc-${theme.type === "dark" ? "800" : "200"})`,
        codeBackground: ({ theme }) =>
          `var(--color-zinc-${theme.type === "dark" ? "900" : "50"})`,
        frames: {
          shadowColor: "transparent",
        },
      },
      themeCssSelector: (theme) =>
        theme.type === "dark" ? `[data-theme="dark"]` : `[data-theme="light"]`,
    }),
    mdx(),
    react(),
  ],
  fonts: [
    {
      provider: fontProviders.google(),
      name: "Noto Sans",
      cssVariable: "--font-noto-sans",
      weights: ["100 900"],
    },
  ],
  image: {
    responsiveStyles: true,
  },
});
