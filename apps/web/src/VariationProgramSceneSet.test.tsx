import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VariationProgramComposer } from "./VariationProgramComposer";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { PromptProgram } from "./api/variationProgramTypes";

const imageRequest = { prompt: "A clean synthetic studio", negativePrompt: "blur", inputAssetIds: [], imageModelSelectionId: "model_fake" };

async function choose(user: ReturnType<typeof userEvent.setup>, name: string, label: string) {
  await user.click(screen.getByRole("combobox", { name }));
  await user.click(await screen.findByRole("option", { name: label }));
}

describe("VariationProgramComposer scene set selection", () => {
  it("sets Situation namespace and restores manual input when the set is cleared", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const original = await client.listPrograms();
    const collection: PromptProgram = {
      ...original[0],
      programId: "vpg_character_scene_set_test",
      label: "Character Scene Collection",
      latestRevisionId: "vpgr_character_scene_set_v1_test",
      latestRevision: {
        ...original[0].latestRevision!,
        programRevisionId: "vpgr_character_scene_set_v1_test",
        programId: "vpg_character_scene_set_test",
        label: "Character Scene Collection",
        programKind: "character_scene",
        kind: "character_scene",
        stages: [...(original[0].latestRevision?.stages ?? []), {
          stageId: "situation",
          roleId: "situation",
          label: "Situation",
          kind: "select_optional",
          required: false,
          optional: true,
          defaultMode: "random",
        }],
      },
    };
    client.listPrograms = async () => [collection, original[0], original[1]];
    client.listSceneSets = async () => [{ id: "set-test", label: "Scene Set Test", description: "ordered set", namespacePrefix: "builtin/situation/set-test", steps: ["step-1", "step-2"] }];
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Situation" });
    await user.click(screen.getByLabelText("Situation filter"));
    const namespace = screen.getByRole("textbox", { name: "Situation namespace filter" });
    await user.type(namespace, "manual/situation");
    await choose(user, "Situation scene set", "Scene Set Test");
    expect(namespace).toHaveValue("builtin/situation/set-test");
    await choose(user, "Situation scene set", "指定なし");
    expect(namespace).toHaveValue("manual/situation");
  });
});
