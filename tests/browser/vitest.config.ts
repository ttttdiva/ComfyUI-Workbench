import { defineConfig } from "vitest/config";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import webConfig from "../../apps/web/vite.config";

const configDirectory = dirname(fileURLToPath(import.meta.url));
const webRoot = resolve(configDirectory, "../../apps/web");

/**
 * Browser-parity harness configuration.
 *
 * This deliberately lives outside the product source tree.  It reuses the
 * web Vite transform and jsdom setup while keeping the browser evidence tests
 * separate from component unit tests.  A real Playwright runtime can replace
 * this harness later without changing the assertions' shared-backend model.
 */
export default defineConfig({
  ...webConfig,
  root: webRoot,
  resolve: {
    ...(webConfig.resolve ?? {}),
    // The harness lives at repository root while the web workspace owns its
    // dependencies.  Keep imports deterministic without adding a second
    // package installation or changing the product package manifest.
    alias: {
      ...(webConfig.resolve?.alias ?? {}),
      react: resolve(webRoot, "node_modules/react"),
      "react-dom": resolve(webRoot, "node_modules/react-dom"),
      "@testing-library/react": resolve(webRoot, "node_modules/@testing-library/react"),
      "@testing-library/user-event": resolve(webRoot, "node_modules/@testing-library/user-event"),
    },
  },
  test: {
    ...webConfig.test,
    environment: "jsdom",
    setupFiles: [resolve(webRoot, "src/test/setup.ts")],
    include: ["../../tests/browser/**/*.test.ts", "../../tests/browser/**/*.test.tsx"],
    css: true,
  },
});
