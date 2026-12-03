import type { PromptComponent } from "./api/variationProgramTypes";

/** 素材と組み込みの双方をキャラクター部品として扱う。 */
export function isCharacterComponent(component: Pick<PromptComponent, "materialCategory" | "roleId">): boolean {
  return component.materialCategory === "character" || component.roleId === "character";
}
