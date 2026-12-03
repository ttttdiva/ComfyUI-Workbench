/// <reference types="vitest/config" />
import { fileURLToPath } from "node:url";
import { defineConfig, loadEnv, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { resolveStudioRuntimeKind, type StudioRuntimeKind } from "./src/runtime/runtimeMode";
import { forbiddenProductionPath } from "./src/runtime/productionModuleBoundary";

export { forbiddenProductionPath } from "./src/runtime/productionModuleBoundary";

const productionRuntimePath = fileURLToPath(new URL("./src/runtime/productionRuntime.tsx", import.meta.url));
const simulationRuntimePath = fileURLToPath(new URL("./src/runtime/simulationRuntime.tsx", import.meta.url));

/** Reject fake/simulation modules from a production Rollup graph. */
export function createProductionModuleBoundaryPlugin(runtimeKind: StudioRuntimeKind): Plugin {
  return {
    name: "generation-studio-production-module-boundary",
    apply: "build",
    generateBundle() {
      if (runtimeKind !== "production") return;
      const offenders = Array.from(this.getModuleIds()).filter(forbiddenProductionPath);
      if (offenders.length > 0) {
        this.error(`Production bundle imports forbidden simulation modules:\n${offenders.join("\n")}`);
      }
    },
  };
}

export default defineConfig(({ mode }) => {
  // Resolve env from the web package directory rather than relying on the
  // caller's cwd.  This makes `vite build --mode production` fail closed even
  // when a fake flag is injected by a shell or CI environment.
  const envDir = fileURLToPath(new URL(".", import.meta.url));
  const env = loadEnv(mode, envDir, "VITE_");
  const runtimeKind = resolveStudioRuntimeKind(mode, env);

  return {
    envDir, // Never load the server repository root .env into the web build.
    plugins: [react(), createProductionModuleBoundaryPlugin(runtimeKind)],
    // 旧ハッシュ済みassetを保持して復旧時の参照を守る。
    build: { emptyOutDir: false },
    resolve: {
      // Vite selects one host at config time, so Rollup never sees the other
      // host's fake imports in a production graph.
      alias: {
        "#studio-runtime": runtimeKind === "simulation" ? simulationRuntimePath : productionRuntimePath,
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: "./src/test/setup.ts",
      css: true,
    },
  };
});
