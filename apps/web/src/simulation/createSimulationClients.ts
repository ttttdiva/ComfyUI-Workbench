import { createFakeApiClient } from "../api/fakeClient";
import { createFakeOutputVisibilityApiClient } from "../api/outputVisibilityClient";
import { createFakeTagDictionaryApiClient } from "../api/tagDictionaryClient";
import { createFakeAssistantEditingApiClient } from "../api/assistantEditingClient";
import { createFakeCaseApiClient } from "../api/caseClient";
import { createFakeCanvasApiClient } from "../api/canvasClient";
import { createFakeCoreApiClient } from "../api/coreClient";
import { createFakeProjectApiClient } from "../api/projectClient";
import { createFakeCreationArtifactsApiClient } from "../api/creationArtifactsClient";
import { createFakeH3ApiClient } from "../api/h3Client";
import { createFakeHandoffApiClient } from "../api/handoffClient";
import { createFakeImageGenerationApiClient } from "../api/imageGenerationClient";
import { createFakeImageToolsApiClient } from "../api/imageToolsClient";
import { createFakeMossCaptionApiClient } from "../api/mossCaptionClient";
import { createFakeLLMApiClient } from "../api/llmClient";
import { createFakeLLMSettingsApiClient } from "../api/llmSettingsClient";
import { createFakePipelineApiClient } from "../api/pipelineClient";
import { createFakeRetrievalApiClient } from "../api/retrievalClient";
import { createFakeVariationProgramApiClient } from "../api/variationProgramClient";
import { createFakeVideoApiClient } from "../api/videoClient";
import type { PipelinePlan } from "../api/pipelineTypes";
import type { PipelineLibraryItem } from "../PipelineWorkspace";

/** Explicit simulation library entries owned by this same composition root. */
export const simulationPipelinePatterns: PipelineLibraryItem[] = [
  { id: "ptv_sim_pattern", label: "Quiet studio composition", detail: "Subject offset left with breathing room", checksum: "p".repeat(64) },
];

export const simulationPipelineIdentities: PipelineLibraryItem[] = [
  { id: "idv_sim_character_a", label: "Character A / published", detail: "Published identity", checksum: "a".repeat(64) },
  { id: "idv_sim_character_b", label: "Character B / published", detail: "Published identity", checksum: "b".repeat(64) },
];

/** Deterministic pipeline contracts are injected by the simulation host. */
export const simulationPipelineStageContracts: PipelinePlan["stageContracts"] = [
  { stageId: "stg_sim_composition_0001", stageIndex: 1, stageType: "composition", adapter: "simulation.composition.v1", workflowDefinitionVersion: "wfv_sim_comp_0001", inputs: ["pattern"], outputs: ["composition_draft"], bindings: {}, constraints: { identity_neutral: true }, capabilityRequirements: [], retryPolicy: {}, optional: false, required: true },
  { stageId: "stg_sim_identity_0001", stageIndex: 2, stageType: "identity_replace", adapter: "simulation.identity_replace.v1", workflowDefinitionVersion: "wfv_sim_identity_0001", inputs: ["composition_draft", "identity"], outputs: ["character_replaced"], bindings: {}, constraints: { preserve: ["pose", "camera", "framing"] }, capabilityRequirements: [], retryPolicy: {}, optional: false, required: true },
  { stageId: "stg_sim_repair_0001", stageIndex: 3, stageType: "repair", adapter: "simulation.anima_polish.v1", workflowDefinitionVersion: "wfv_sim_polish_0001", inputs: ["character_replaced"], outputs: ["final_output"], bindings: {}, constraints: { repair: true }, capabilityRequirements: [], retryPolicy: {}, optional: true, required: false },
];

/**
 * All in-memory adapters are constructed here, at the explicit simulation
 * host boundary. ProductionRuntime must not import this module.
 */
export interface SimulationClientOptions {
  /**
   * Include the optional artifact/revision/media adapters used by the full
   * simulation host. Component tests that exercise the legacy-compatible App
   * shell can omit them while still receiving the same core composition.
   */
  includeOptional?: boolean;
}

export function createSimulationClients(options: SimulationClientOptions = {}) {
  const core = {
    apiClient: createFakeApiClient(),
    coreApiClient: createFakeCoreApiClient(),
    projectApiClient: createFakeProjectApiClient(),
    llmApiClient: createFakeLLMApiClient(),
    llmSettingsApiClient: createFakeLLMSettingsApiClient(),
    h3ApiClient: createFakeH3ApiClient(),
    videoApiClient: createFakeVideoApiClient(),
    pipelineApiClient: createFakePipelineApiClient(),
    pipelineStageContracts: simulationPipelineStageContracts,
    pipelineSimulationPatterns: simulationPipelinePatterns,
    pipelineSimulationIdentities: simulationPipelineIdentities,
    retrievalApiClient: createFakeRetrievalApiClient(),
    canvasApiClient: createFakeCanvasApiClient(),
  };
  if (options.includeOptional === false) return core;
  return {
    ...core,
    assistantEditingApiClient: createFakeAssistantEditingApiClient(),
    creationArtifactsApiClient: createFakeCreationArtifactsApiClient(),
    imageGenerationApiClient: createFakeImageGenerationApiClient(),
    imageToolsApiClient: createFakeImageToolsApiClient(),
    mossCaptionApiClient: createFakeMossCaptionApiClient(),
    tagDictionaryApiClient: createFakeTagDictionaryApiClient(),
    outputVisibilityApiClient: createFakeOutputVisibilityApiClient(),
    variationProgramApiClient: createFakeVariationProgramApiClient(),
    handoffApiClient: createFakeHandoffApiClient(),
    caseApiClient: createFakeCaseApiClient(),
  };
}

export type SimulationClients = ReturnType<typeof createSimulationClients>;
