import type { PromptComponent } from "./api/variationProgramTypes";
import { toImageCommandComponentRef, upsertImageCommandDirective, type ImageCommandDraft } from "./imageCommandComposer";

/** Catalogの選択は指定された既存CharacterSlotだけを置換する。 */
export function applyCatalogCharacterToSlot(draft: ImageCommandDraft, component: PromptComponent, slotIndex: number): ImageCommandDraft {
  if (!Number.isInteger(slotIndex) || slotIndex < 0 || slotIndex >= draft.partySize) throw new Error("選択先のキャラクタースロットが変更されました。もう一度開いてください。");
  if (component.roleId !== "character" || component.latestRevision?.componentRevisionId !== component.latestRevisionId) throw new Error("キャラクター素材のリビジョンを確認できませんでした。");
  const reference = toImageCommandComponentRef(component, "character");
  if (!reference) throw new Error("このキャラクター素材は現在選択できません。");
  return upsertImageCommandDirective(draft, { roleId: "character", slotIndex, component: reference });
}
