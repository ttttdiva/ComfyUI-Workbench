import {
  createEmptyImageCommandDraft,
  isImageCommandRole,
  setImageCommandPartySize,
  upsertImageCommandDirective,
  addImageCommandFragment,
  type ImageCommandDraft,
} from "./imageCommandComposer";
import type { PromptBundle, PromptBundleFragment } from "./api/variationProgramTypes";

/**
 * Expand a resolved server bundle into the identity-only Direct Compose
 * draft.  The component deliberately consumes no template/prompt fields and
 * returns undefined for unavailable or malformed bundle projections.
 */
export function promptBundleToDirectComposeDraft(bundle: PromptBundle): ImageCommandDraft | undefined {
  if (!bundle.available || ![1, 2, 3].includes(bundle.partySize) || !Array.isArray(bundle.roleOverrides) || !Array.isArray(bundle.fragments) || !Array.isArray(bundle.unavailableReasons)) return undefined;
  if (bundle.unavailableReasons.length > 0) return undefined;
  const overrideKeys = new Set<string>();
  for (const override of bundle.roleOverrides) {
    if (
      !override
      || override.mode !== "fixed"
      || !override.stageId
      || !override.component
      || override.component.componentKind !== "selectable"
      || !override.component.componentId
      || !override.component.componentRevisionId
      || override.fixedComponentRevisionId !== override.component.componentRevisionId
      || !override.component.label
      || !override.component.namespacePath
      || (override.slotIndex !== undefined && (!Number.isInteger(override.slotIndex) || override.slotIndex < 0 || override.slotIndex >= bundle.partySize))
    ) return undefined;
    const roleId = override.roleId;
    if (!isImageCommandRole(roleId) || override.component.roleId !== roleId) return undefined;
    const key = `${roleId}:${override.slotIndex ?? "common"}`;
    if (overrideKeys.has(key)) return undefined;
    overrideKeys.add(key);
  }
  for (const fragment of bundle.fragments) {
    if (
      !fragment
      || fragment.componentKind !== "fragment"
      || !fragment.componentId
      || !fragment.componentRevisionId
      || !fragment.label
      || !fragment.namespacePath
    ) return undefined;
  }
  const fragmentKeys = new Set<string>();
  for (const fragment of bundle.fragments) {
    const key = `${fragment.componentId}:${fragment.componentRevisionId}`;
    if (fragmentKeys.has(key)) return undefined;
    fragmentKeys.add(key);
  }
  let draft = setImageCommandPartySize(createEmptyImageCommandDraft(), bundle.partySize);
  for (const override of bundle.roleOverrides) {
    if (!isImageCommandRole(override.roleId)) return undefined;
    const roleId = override.roleId;
    draft = upsertImageCommandDirective(draft, {
      roleId,
      ...(override.slotIndex === undefined ? {} : { slotIndex: override.slotIndex }),
      component: {
        roleId,
        componentId: override.component.componentId,
        componentRevisionId: override.component.componentRevisionId,
        label: override.component.label,
        namespacePath: override.component.namespacePath,
      },
    });
  }
  for (const fragment of bundle.fragments) {
    const identity = fragmentIdentity(fragment);
    if (!identity) return undefined;
    draft = addImageCommandFragment(draft, identity);
  }
  if (draft.directives.length !== bundle.roleOverrides.length || draft.fragments?.length !== bundle.fragments.length) return undefined;
  return draft;
}

function fragmentIdentity(fragment: PromptBundleFragment) {
  if (!fragment.componentId || !fragment.componentRevisionId || !fragment.label) return undefined;
  return {
    componentId: fragment.componentId,
    componentRevisionId: fragment.componentRevisionId,
    label: fragment.label,
    namespacePath: fragment.namespacePath,
    componentKind: "fragment" as const,
  };
}

export const promptBundleToImageCommandDraft = promptBundleToDirectComposeDraft;
