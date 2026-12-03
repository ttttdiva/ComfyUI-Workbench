import { describe, expect, it } from "vitest";

import mainSource from "../main.tsx?raw";
import appSource from "../App.tsx?raw";
import apiIndexSource from "../api/index.ts?raw";
import canvasSource from "../CanvasWorkspace.tsx?raw";
import retrievalSource from "../RetrievalWorkspace.tsx?raw";
import llmSource from "../LLMWorkspace.tsx?raw";
import imageGenerationSource from "../ImageGenerationComposer.tsx?raw";
import variationProgramSource from "../VariationProgramComposer.tsx?raw";
import pipelineWorkspaceSource from "../PipelineWorkspace.tsx?raw";
import handoffSource from "../HandoffDrawer.tsx?raw";
import caseSource from "../CaseBundleWorkspace.tsx?raw";
import h3Source from "../H3Workspace.tsx?raw";
import pipelineClientSource from "../api/pipelineClient.ts?raw";
import simulationFactorySource from "../simulation/createSimulationClients.ts?raw";
import testHelperSource from "../test/createSimulationAppProps.ts?raw";
import productionRuntimeSource from "./productionRuntime.tsx?raw";
import simulationRuntimeSource from "./simulationRuntime.tsx?raw";
import viteConfigSource from "../../vite.config.ts?raw";
import { forbiddenProductionPath } from "./productionModuleBoundary";

const productionReachableComponents = {
  App: appSource,
  CanvasWorkspace: canvasSource,
  RetrievalWorkspace: retrievalSource,
  LLMWorkspace: llmSource,
  PipelineWorkspace: pipelineWorkspaceSource,
  HandoffDrawer: handoffSource,
  CaseBundleWorkspace: caseSource,
  H3Workspace: h3Source,
};

describe("WS07 Slice A runtime boundary", () => {
  it("keeps the API barrel production-safe by exposing HTTP clients only", () => {
    expect(apiIndexSource).not.toMatch(/\bcreateFake[A-Za-z0-9_]*\b/);
    expect(apiIndexSource).toContain("createHttpApiClient");
  });

  it("keeps main as a runtime mount only", () => {
    expect(mainSource).toContain('from "#studio-runtime"');
    expect(mainSource).not.toMatch(/\bcreateFake[A-Za-z0-9_]*\b/);
    expect(mainSource).not.toMatch(/\bcreateHttp[A-Za-z0-9_]*\b/);
    expect(mainSource).not.toContain("createBrowserAuthSession");
    expect(mainSource).not.toContain("VITE_USE_FAKE_API");
    expect(mainSource).not.toContain("VITE_ENABLE_FAKE_LLM");
  });

  it.each(Object.entries(productionReachableComponents))(
    "%s never constructs a fake client",
    (_name, source) => {
      expect(source).not.toMatch(/\bcreateFake[A-Za-z0-9_]*\s*\(/);
    },
  );

  it("keeps production host construction independent from simulation composition", () => {
    expect(productionRuntimeSource).toMatch(/createHttp[A-Z]/);
    expect(productionRuntimeSource).toContain("createHttpImageTransformApiClient");
    expect(productionRuntimeSource).toContain("imageTransformApiClient");
    expect(productionRuntimeSource).not.toMatch(/\bcreateFake[A-Za-z0-9_]*\b/);
    expect(productionRuntimeSource).not.toContain("../simulation/");
    expect(productionRuntimeSource).not.toContain("pipelineSimulationPatterns");
    expect(productionRuntimeSource).not.toContain("pipelineSimulationIdentities");
  });

  it("does not expose the retired V1 Variation surface through production composition", () => {
    const sources = [appSource, llmSource, imageGenerationSource, variationProgramSource, productionRuntimeSource];
    for (const source of sources) {
      expect(source).not.toMatch(/VariationApiClient|variationApiClient|legacyApiClient|createHttpVariationApiClient|create_variation_router/);
      expect(source).not.toMatch(/\/api\/v1\/variation-(?:candidates|previews)/);
    }
  });

  it("owns simulation Pipeline fixtures only at the simulation composition root", () => {
    expect(simulationFactorySource).toContain("simulationPipelineStageContracts");
    expect(simulationFactorySource).toContain("simulationPipelinePatterns");
    expect(simulationFactorySource).toContain("simulationPipelineIdentities");
    expect(simulationRuntimeSource).toContain("createSimulationClients");
    expect(testHelperSource).toContain("createSimulationClients");
    expect(testHelperSource).not.toMatch(/\bcreateFake[A-Za-z0-9_]*\s*\(/);
  });

  it("does not synthesize fake Pipeline transport identities in the production mapper", () => {
    const productionMapper = pipelineClientSource.split("export function createFakePipelineApiClient")[0];
    expect(productionMapper).not.toMatch(/\b(?:stg|sgr|wfv)_fake_/);
    expect(productionMapper).not.toMatch(/\b(?:stg|sgr|wfv)_(?:fake|sim)_/i);
    expect(productionMapper).not.toMatch(/\bsimulation\.[A-Za-z0-9_.-]+/i);
  });

  it("does not synthesize Pipeline fixture checksums in App", () => {
    expect(appSource).not.toContain('"a".repeat(64)');
    expect(appSource).not.toContain('"b".repeat(64)');
    expect(appSource).not.toContain("simulationChecksumsAllowed");
  });

  it("resolves fake flags during Vite config evaluation", () => {
    expect(viteConfigSource).toContain("loadEnv");
    expect(viteConfigSource).toContain("resolveStudioRuntimeKind");
    expect(viteConfigSource).toContain('runtimeKind === "simulation"');
    expect(forbiddenProductionPath("/repo/apps/web/src/api/fakeClient.ts")).toBe(true);
    expect(forbiddenProductionPath("/repo/apps/web/src/simulation/createSimulationClients.ts")).toBe(true);
    expect(forbiddenProductionPath("/repo/apps/web/src/runtime/simulationRuntime.tsx")).toBe(true);
    expect(forbiddenProductionPath("/repo/apps/web/src/api/coreClient.ts")).toBe(false);
  });
});
