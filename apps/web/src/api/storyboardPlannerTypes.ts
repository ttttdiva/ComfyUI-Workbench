/**
 * Public frontend entry point for the single storyboard-planner.v1 contract.
 *
 * The canonical domain types and the one snake_case/camelCase normalizer live
 * in ../storyboardPlannerTypes. This module only keeps the existing UI import
 * path and the non-throwing form validators; it does not define a second DTO.
 */
export {
  STORYBOARD_PLANNER_CONTRACT_VERSION,
  STORYBOARD_PLANNER_DEFAULT_SCENE_COUNT,
  STORYBOARD_PLANNER_MIN_SCENE_COUNT,
  STORYBOARD_PLANNER_MAX_SCENES,
  STORYBOARD_PLANNER_MAX_SCENE_COUNT,
  STORYBOARD_PLANNER_MAX_DIRECTION_LENGTH,
  STORYBOARD_PLANNER_MAX_TITLE_LENGTH,
  STORYBOARD_PLANNER_MAX_DESCRIPTION_LENGTH,
  STORYBOARD_PLANNER_MAX_SCENE_FIELD_LENGTH,
  STORYBOARD_PLANNER_MAX_TAGS,
  STORYBOARD_PLANNER_MAX_TAG_LENGTH,
  STORYBOARD_PLANNER_MAX_CLOTHING_REINFORCEMENTS,
  STORYBOARD_PLANNER_MAX_CLOTHING_REGION_LENGTH,
  STORYBOARD_PLANNER_MAX_CLOTHING_TAGS,
  STORYBOARD_PLANNER_MAX_NEGATIVE_DELTA_LENGTH,
  compileStoryboardScene,
  applyStoryboardPlannerProposal,
  markStoryboardItemHumanEdited,
  plannerContextFromCharacter,
  normalizeStoryboardPlannerProposal,
  validateStoryboardPlannerProposalResult,
} from "../storyboardPlannerTypes";

import {
  validateStoryboardPlannerProposal as validateCanonicalProposal,
} from "../storyboardPlannerTypes";
import type {
  StoryboardClothingReinforcement,
  StoryboardClothingRegion,
  StoryboardPromptComponentRef,
  StoryboardCharacterCandidate,
  StoryboardCharacterProposal,
  StoryboardCharacterResolution,
  StoryboardCharacterResolutionStatus,
  StoryboardReusableCharacterContext,
  StoryboardSceneProposal,
  StoryboardPlannerProposal as CanonicalStoryboardPlannerProposal,
  StoryboardPlannerSource,
  StoryboardPlannerRequest,
  StoryboardPlannerClient,
  StoryboardPlannerApplyInput as CanonicalStoryboardPlannerApplyInput,
  StoryboardPlannerApplyResponse,
  StoryboardPlannerCancelResponse,
  StoryboardPlannerApplyOptions,
  StoryboardPlannerApplyResult,
  StoryboardPlannerProviderOption,
  StoryboardPlannerModelOption,
  StoryboardPlannerAssistantSelection,
  StoryboardPlannerPlanRequest,
  StoryboardPlannerEditableSceneField,
  StoryboardPlannerValidationResult,
} from "../storyboardPlannerTypes";

export type {
  StoryboardClothingRegion,
  StoryboardClothingReinforcement,
  StoryboardPromptComponentRef,
  StoryboardCharacterCandidate,
  StoryboardCharacterProposal,
  StoryboardCharacterResolution,
  StoryboardCharacterResolutionStatus,
  StoryboardReusableCharacterContext,
  StoryboardSceneProposal,
  CanonicalStoryboardPlannerProposal,
  StoryboardPlannerSource,
  StoryboardPlannerRequest,
  StoryboardPlannerClient,
  CanonicalStoryboardPlannerApplyInput,
  StoryboardPlannerApplyResponse,
  StoryboardPlannerCancelResponse,
  StoryboardPlannerApplyOptions,
  StoryboardPlannerApplyResult,
  StoryboardPlannerProviderOption,
  StoryboardPlannerModelOption,
  StoryboardPlannerAssistantSelection,
  StoryboardPlannerPlanRequest,
  StoryboardPlannerEditableSceneField,
  StoryboardPlannerValidationResult,
};

/** Existing UI names remain aliases of the canonical proposal/scene types. */
export type StoryboardPlannerProposal = CanonicalStoryboardPlannerProposal;
export type StoryboardPlannerSceneProposal = StoryboardSceneProposal;
export type StoryboardPlannerClothingReinforcement = StoryboardClothingReinforcement;
export type StoryboardPlannerApplyInput = CanonicalStoryboardPlannerApplyInput;

export function validateStoryboardPlannerPlanRequest(
  input: Partial<StoryboardPlannerRequest> & { requestedSceneCount?: number; providerId?: string; modelId?: string },
): StoryboardPlannerValidationResult {
  const errors: string[] = [];
  if (typeof input.direction !== "string" || input.direction.trim().length === 0 || input.direction.length > 2_000) {
    errors.push("Enter a natural-language direction before planning.");
  }
  const count = input.requestedSceneCount ?? input.sceneCount;
  if (typeof count !== "number" || !Number.isSafeInteger(count) || count < 1 || count > 12) {
    errors.push("Requested scene count must be an integer from 1 to 12.");
  }
  if (typeof input.providerId !== "string" || input.providerId.trim().length === 0) errors.push("Choose an Assistant provider.");
  if (typeof input.modelId !== "string" || input.modelId.trim().length === 0) errors.push("Choose an Assistant model.");
  return { valid: errors.length === 0, errors };
}

export function validateStoryboardPlannerProposal(value: unknown, expectedSceneCount?: number): StoryboardPlannerValidationResult {
  try {
    validateCanonicalProposal(value, expectedSceneCount === undefined ? {} : { sceneCount: expectedSceneCount });
    return { valid: true, errors: [] };
  } catch (error: unknown) {
    return { valid: false, errors: [error instanceof Error ? error.message : "The Assistant proposal is malformed."] };
  }
}

export function isStoryboardPlannerProposal(value: unknown, expectedSceneCount?: number): value is StoryboardPlannerProposal {
  return validateStoryboardPlannerProposal(value, expectedSceneCount).valid;
}

export function isRenderableStoryboardPlannerProposal(value: unknown, expectedSceneCount?: number): value is StoryboardPlannerProposal {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const proposal = value as Record<string, unknown>;
  if (typeof proposal.proposalId !== "string" || typeof proposal.contractVersion !== "string" || proposal.contractVersion !== "storyboard-planner.v1") return false;
  if (!Array.isArray(proposal.scenes) || proposal.scenes.length === 0 || proposal.scenes.length > 12) return false;
  if (expectedSceneCount !== undefined && proposal.scenes.length !== expectedSceneCount) return false;
  return proposal.scenes.every((scene) => {
    if (!scene || typeof scene !== "object" || Array.isArray(scene)) return false;
    const item = scene as Record<string, unknown>;
    return Number.isSafeInteger(item.ordinal)
      && Number(item.ordinal) >= 1
      && typeof item.title === "string"
      && typeof item.description === "string"
      && Array.isArray(item.dynamicTags)
      && Array.isArray(item.clothingReinforcement)
      && Array.isArray(item.negativeDelta);
  });
}
