import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { StoryboardCharacterContextEditor } from "./StoryboardCharacterContextEditor";
import type { PromptComponent } from "./api/variationProgramTypes";

const component: PromptComponent = {
  componentId: "cmp_character_aoi",
  componentKind: "selectable",
  roleId: "character",
  namespacePath: "characters/aoi",
  status: "active",
  latestRevisionId: "crv_character_aoi",
  latestRevision: {
    componentRevisionId: "crv_character_aoi",
    componentId: "cmp_character_aoi",
    revision: 2,
    label: "Aoi identity",
    templateSource: "Aoi identity source",
    positiveSegments: [],
    negativeTemplateSource: "",
    parameters: {},
    exports: {},
    compatibility: { provides: [], requiresAll: [], requiresAny: [], excludes: [] },
    metadata: {},
    baseWeight: 1,
    qualityScore: 1,
    checksum: "a".repeat(64),
    immutable: true,
    createdAt: new Date().toISOString(),
  },
  createdAt: new Date().toISOString(),
  updatedAt: new Date().toISOString(),
};

describe("StoryboardCharacterContextEditor", () => {
  it("persists Prompt Component identity refs separately from reusable text", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<StoryboardCharacterContextEditor character={{ name: "Aoi" }} promptComponents={[component]} onChange={onChange} />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Storyboard identity Prompt Component" }), "crv_character_aoi");
    expect(onChange).toHaveBeenLastCalledWith(expect.objectContaining({
      prompt_component_ref: expect.objectContaining({ component_id: "cmp_character_aoi", component_revision_id: "crv_character_aoi" }),
      prompt_component_refs: [expect.objectContaining({ component_id: "cmp_character_aoi", component_revision_id: "crv_character_aoi" })],
    }));
    expect(onChange.mock.calls.at(-1)?.[0]).not.toHaveProperty("templateSource");
  });

  it("edits global character fields without touching scene deltas", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<StoryboardCharacterContextEditor character={{ name: "Aoi", positive_prompt: "identity" }} onChange={onChange} />);
    const tags = screen.getByRole("textbox", { name: "Storyboard character base tags" });
    await user.clear(tags);
    fireEvent.change(tags, { target: { value: "identity, blue eyes" } });
    expect(onChange).toHaveBeenLastCalledWith({ name: "Aoi", positive_prompt: "identity, blue eyes" });
  });
});
