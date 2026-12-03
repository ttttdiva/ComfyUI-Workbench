import { describe, expect, it } from "vitest";
import { applyCatalogCharacterToSlot } from "./characterCatalogSelection";
import { mapComponent } from "./api/variationProgramClient";
import { toImageCommandComponentRef, upsertImageCommandDirective, type ImageCommandDraft } from "./imageCommandComposer";

const component = (id: string, role = "character") => mapComponent({ component_id: id, role_id: role, status: "active", component_kind: "selectable", namespace_path: `catalog/${id}`, latest_revision_id: `${id}-r1`, latest_revision: { component_id: id, component_revision_id: `${id}-r1`, label: id } });
describe("applyCatalogCharacterToSlot", () => {
  it("指定slotのcharacterだけを置換し、他キャラ・衣装・pose・背景とrevision pinを維持する", () => {
    let draft: ImageCommandDraft = { partySize: 3, directives: [], fragments: [] };
    for (const [id, role, slotIndex] of [["first", "character", 0], ["old", "character", 1], ["coat", "outfit", 1], ["stand", "pose", 1], ["park", "background", undefined]] as const) {
      const ref = toImageCommandComponentRef(component(id, role))!;
      draft = upsertImageCommandDirective(draft, { roleId: role, slotIndex, component: ref });
    }
    const next = applyCatalogCharacterToSlot(draft, component("new"), 1);
    expect(next.directives.filter(item => item.roleId === "character").map(item => [item.slotIndex, item.component.componentId])).toEqual([[0, "first"], [1, "new"]]);
    expect(next.directives.find(item => item.roleId === "character" && item.slotIndex === 1)?.component.componentRevisionId).toBe("new-r1");
    expect(next.directives.filter(item => item.roleId !== "character")).toEqual(draft.directives.filter(item => item.roleId !== "character"));
    expect(draft.directives.some(item => item.component.componentId === "old")).toBe(true);
  });
  it.each([-1, 1.5, 3, NaN])("不正または削除されたslot %sを拒否する", slot => {
    expect(() => applyCatalogCharacterToSlot({ partySize: 3, directives: [] }, component("new"), slot)).toThrow();
  });
  it("character以外・archived・revision不一致を拒否する", () => {
    const draft: ImageCommandDraft = { partySize: 1, directives: [] };
    expect(() => applyCatalogCharacterToSlot(draft, component("coat", "outfit"), 0)).toThrow();
    expect(() => applyCatalogCharacterToSlot(draft, { ...component("new"), status: "archived" }, 0)).toThrow();
    expect(() => applyCatalogCharacterToSlot(draft, { ...component("new"), latestRevisionId: "different" }, 0)).toThrow();
  });
});
