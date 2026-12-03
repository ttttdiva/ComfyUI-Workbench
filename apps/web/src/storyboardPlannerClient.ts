import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import type {
  SequenceStoryboardApiClient,
  SequenceStoryboardPlanInput,
} from "./api/sequenceClient";
import type {
  StoryboardPlannerApplyInput,
  StoryboardPlannerApplyResponse,
  StoryboardPlannerCancelResponse,
  StoryboardPlannerClient,
  StoryboardPlannerProposal,
} from "./storyboardPlannerTypes";
import { normalizeStoryboardPlannerProposal } from "./storyboardPlannerTypes";

/**
 * Compatibility-facing request shape retained for existing Workspace callers.
 * The canonical Sequence adapter receives the same identity and concurrency
 * pins without projecting scenes in the browser.
 */
type ScenarioPlannerSource = Pick<ImageGenerationApiClient, "createScenarioDraft">;
type CanonicalPlannerSource = SequenceStoryboardApiClient | { sequenceClient: SequenceStoryboardApiClient };
type PlannerSource = CanonicalPlannerSource | ScenarioPlannerSource;

const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

function sequenceSource(source: PlannerSource): SequenceStoryboardApiClient | undefined {
  const candidate: unknown = "sequenceClient" in source ? source.sequenceClient : source;
  if (!candidate || typeof candidate !== "object") return undefined;
  return typeof (candidate as { planStoryboard?: unknown }).planStoryboard === "function"
    ? candidate as SequenceStoryboardApiClient
    : undefined;
}

function createCanonicalStoryboardPlannerClient(source: SequenceStoryboardApiClient): StoryboardPlannerClient {
  return {
    async planScenes(input) {
      if (input.signal?.aborted) throw new DOMException("Planning cancelled", "AbortError");
      const request: SequenceStoryboardPlanInput = {
        direction: input.direction,
        sceneCount: input.sceneCount,
        context: input.context,
        characterId: input.characterId,
        characterQuery: input.characterQuery,
        providerId: input.providerId,
        modelId: input.modelId,
        // Keep the proposal's original base revision separate from the
        // revision fence used by Apply; the Sequence client serializes this
        // as the planner request's explicit revision.
        baseRevision: input.baseRevision,
        imageModelSelectionId: input.imageModelSelectionId,
        operationIdempotencyKey: input.operationIdempotencyKey,
        signal: input.signal,
      };
      const proposal = await source.planStoryboard(input.storyboardId, request);
      if (input.signal?.aborted) throw new DOMException("Planning cancelled", "AbortError");
      return normalizeStoryboardPlannerProposal(proposal, {
        storyboardId: input.storyboardId,
        sceneCount: input.sceneCount,
        baseRevision: input.baseRevision,
      }) as StoryboardPlannerProposal;
    },
    async applyPlan(input: StoryboardPlannerApplyInput): Promise<StoryboardPlannerApplyResponse> {
      return source.applyStoryboardPlan(input.proposal.storyboardId, input.proposalId, input);
    },
    async cancelPlan(storyboardId: string, proposalId: string, signal?: AbortSignal): Promise<StoryboardPlannerCancelResponse> {
      return signal === undefined
        ? source.cancelStoryboardPlan(storyboardId, proposalId)
        : source.cancelStoryboardPlan(storyboardId, proposalId, { signal });
    },
  };
}

/**
 * Explicit compatibility seam for old Scenario facades.  It accepts only a
 * server-returned canonical proposal envelope; it deliberately does not turn
 * Scenario scenes into planner scenes or invent Sequence item IDs.
 */
export function createLegacyStoryboardPlannerClient(source: ScenarioPlannerSource): StoryboardPlannerClient {
  return {
    async planScenes(input) {
      if (input.signal?.aborted) throw new DOMException("Planning cancelled", "AbortError");
      if (!source.createScenarioDraft) throw new Error("Storyboard Assistant planning is unavailable.");
      const snapshot = await source.createScenarioDraft({
        character: input.context as unknown as Record<string, unknown>,
        sceneCount: input.sceneCount,
        imageModelSelectionId: input.imageModelSelectionId ?? "",
        mode: "llm",
        direction: input.direction,
        outputLanguage: "Japanese",
        reviewBeforeGeneration: true,
      });
      const envelope = record(snapshot);
      const proposal = envelope.proposal ?? envelope.plan;
      if (!proposal || typeof proposal !== "object" || Array.isArray(proposal)) {
        throw new Error("The legacy Scenario planner did not return a canonical Storyboard proposal.");
      }
      if (input.signal?.aborted) throw new DOMException("Planning cancelled", "AbortError");
      return normalizeStoryboardPlannerProposal(proposal, {
        storyboardId: input.storyboardId,
        sceneCount: input.sceneCount,
        baseRevision: input.baseRevision,
      });
    },
  };
}

/**
 * Canonical planner factory.  Sequence methods are the normal path; the
 * legacy Scenario adapter remains available only as an explicit compatibility
 * fallback for existing integrations that have not migrated their source.
 */
export function createStoryboardPlannerClient(source: PlannerSource): StoryboardPlannerClient {
  const canonical = sequenceSource(source);
  if (canonical) return createCanonicalStoryboardPlannerClient(canonical);
  if ("createScenarioDraft" in source) return createLegacyStoryboardPlannerClient(source);
  throw new Error("A canonical Sequence storyboard planner source is required.");
}

export default createStoryboardPlannerClient;
