import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ScenarioComposer } from "./ScenarioComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import type { ImageGenerationCatalog, ScenarioApiResult, ScenarioDraftInput, ScenarioSnapshot } from "./api/imageGenerationTypes";

describe("ScenarioComposer", () => {
  it("creates editable scenes without creating Runs until Generate", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ScenarioComposer apiClient={client} />);
    const selector = await screen.findByRole("combobox", { name: "Image Model" });
    expect(within(selector).getByRole("option", { name: /NovelAI V5 Full/i })).toBeInTheDocument();
    await user.clear(screen.getByRole("spinbutton", { name: "Scene count" }));
    await user.type(screen.getByRole("spinbutton", { name: "Scene count" }), "2");
    await user.click(screen.getByRole("button", { name: /Create story draft/i }));
    expect(screen.getByRole("region", { name: "Scenes" })).toBeInTheDocument();
    expect(screen.queryByText(/review before generation/i)).not.toBeInTheDocument();
    expect(createGeneration).not.toHaveBeenCalled();
    const visualPrompt = screen.getByRole("textbox", { name: "Scene 1 visual prompt" });
    await user.clear(visualPrompt);
    await user.type(visualPrompt, "edited final prompt");
    expect(createGeneration).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /Generate all scenes/i }));
    expect(createGeneration).toHaveBeenCalledTimes(2);
    expect(createGeneration.mock.calls[0][0]).toEqual(expect.objectContaining({ imageModelSelectionId: "ims_fake_novelai_v5_full", generationSettings: expect.any(Object), prompt: expect.stringContaining("edited final prompt") }));
  });

  it("allows a generated scene to regenerate with a different catalog model", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ScenarioComposer apiClient={client} />);
    await screen.findByRole("combobox", { name: "Image Model" });
    await user.click(screen.getByRole("button", { name: /Create story draft/i }));
    const model = screen.getByRole("combobox", { name: "Regenerate model for scene 1" });
    await user.selectOptions(model, "ims_fake_sdxl_illustrious");
    await user.click(screen.getAllByRole("button", { name: /Generate scene/i })[0]);
    expect(createGeneration).toHaveBeenCalledWith(expect.objectContaining({ imageModelSelectionId: "ims_fake_sdxl_illustrious" }));
  });

  it("prefers the server Scenario draft/generate facade and keeps inline character prompts", async () => {
    const user = userEvent.setup();
    const base = createFakeImageGenerationApiClient();
    const snapshot: ScenarioSnapshot = {
      id: "scn_fake_server",
      characterId: "character-default",
      character: { name: "Starter character", positive_prompt: "starter" },
      situationId: "situation-quiet-studio",
      sceneCount: 1,
      imageModelSelectionId: "ims_fake_novelai_v5_full",
      status: "draft",
      title: "Quiet studio",
      story: { title: "Quiet studio", summary: "", scenes: [{ ordinal: 1, title: "Scene 1", description: "A scene", visualPrompt: "starter, soft light", negativePrompt: "", speaker: "", dialogue: "(no dialogue)", placement: "bottom" }] },
      scenes: [{ sceneId: "scene-1", ordinal: 1, story: { ordinal: 1, title: "Scene 1", description: "A scene", visualPrompt: "starter, soft light", negativePrompt: "", speaker: "", dialogue: "(no dialogue)", placement: "bottom" }, runs: [] }],
    };
    const createScenarioDraft = vi.fn(async (_input: ScenarioDraftInput) => snapshot);
    const updateScenarioStory = vi.fn(async () => snapshot);
    const generateScenario = vi.fn(async (): Promise<ScenarioApiResult> => ({ scenario: { ...snapshot, status: "queued" }, runs: [{ sceneOrdinal: 1, job: { id: "run_server_1", status: "queued", progress: 0, prompt: "server", profile: "Image generation", seed: 0, createdAt: new Date().toISOString() } }] }));
    const regenerateScenarioScene = vi.fn(async (_id: string, _ordinal: number, input?: { imageModelSelectionId?: string }): Promise<ScenarioApiResult> => ({ scenario: { ...snapshot, status: "queued" }, runs: [{ sceneOrdinal: 1, job: { id: "run_server_2", status: "queued", progress: 0, prompt: input?.imageModelSelectionId ?? "server", profile: "Image generation", seed: 0, createdAt: new Date().toISOString() } }] }));
    const client = { ...base, createScenarioDraft, updateScenarioStory, generateScenario, regenerateScenarioScene };
    const createGeneration = vi.spyOn(base, "createGeneration");
    render(<ScenarioComposer apiClient={client} />);
    await screen.findByRole("combobox", { name: "Image Model" });
    await user.click(screen.getByRole("button", { name: /Create story draft/i }));
    expect(createScenarioDraft).toHaveBeenCalledWith(expect.objectContaining({ imageModelSelectionId: "ims_fake_novelai_v5_full", character: expect.objectContaining({ name: "Starter character", positive_prompt: "Starter character" }) }));
    expect(createScenarioDraft.mock.calls[0][0]).not.toHaveProperty("reviewBeforeGeneration");
    await screen.findByRole("region", { name: "Scenes" });
    await user.click(screen.getByRole("button", { name: /Generate all scenes/i }));
    await waitFor(() => expect(updateScenarioStory).toHaveBeenCalledWith("scn_fake_server", expect.objectContaining({ scenes: expect.any(Array) })));
    expect(generateScenario).toHaveBeenCalledWith("scn_fake_server", expect.objectContaining({ story: expect.any(Object) }));
    expect(createGeneration).not.toHaveBeenCalled();
    await user.selectOptions(screen.getByRole("combobox", { name: "Regenerate model for scene 1" }), "ims_fake_sdxl_illustrious");
    await user.click(screen.getByRole("button", { name: /Regenerate scene/i }));
    await waitFor(() => expect(regenerateScenarioScene).toHaveBeenCalledWith("scn_fake_server", 1, expect.objectContaining({ imageModelSelectionId: "ims_fake_sdxl_illustrious" })));
  });

  it("updates one scene's final prompt directly from its Assistant instruction", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const onAssistantUpdate = vi.fn(async ({ scene, instruction }: { scene: { visualPrompt: string }; instruction: string }) => ({
      visualPrompt: `${scene.visualPrompt} · ${instruction}`,
      negativePrompt: "soft focus",
    }));
    render(<ScenarioComposer apiClient={client} onAssistantUpdate={onAssistantUpdate} />);
    await screen.findByRole("combobox", { name: "Image Model" });
    await user.click(screen.getByRole("button", { name: /Create story draft/i }));
    const sceneOne = screen.getAllByRole("article")[0];
    const instruction = await within(sceneOne).findByRole("textbox", { name: "Scene 1 Assistant instruction" });
    await user.type(instruction, "warmer light");
    await user.click(within(sceneOne).getByRole("button", { name: "Update prompt with Assistant" }));
    await waitFor(() => expect(onAssistantUpdate).toHaveBeenCalledWith(expect.objectContaining({ instruction: "warmer light" })));
    expect((screen.getByRole("textbox", { name: "Scene 1 visual prompt" }) as HTMLTextAreaElement).value).toContain("warmer light");
    expect(screen.getByRole("textbox", { name: "Scene 1 negative prompt" })).toHaveValue("soft focus");
    expect(screen.queryByRole("button", { name: /Apply|Discard|Review|Confirm/i })).not.toBeInTheDocument();
  });

  it("requires one explicit native-cloud acknowledgement and omits unsupported negative prompts", async () => {
    const user = userEvent.setup();
    const client = createFakeImageGenerationApiClient();
    const catalog = await client.getImageGenerationCatalog!();
    const nativeCatalog: ImageGenerationCatalog = {
      ...catalog,
      selections: [{ ...catalog.selections[0], imageModelSelectionId: "ims_native_openai", label: "GPT Image 2", requiresMeteredConfirmation: true, defaults: { quality: "medium" } }],
      defaults: { image_model_selection_id: "ims_native_openai" },
    };
    client.getImageGenerationCatalog = vi.fn(async () => nativeCatalog);
    const createGeneration = vi.spyOn(client, "createGeneration");
    render(<ScenarioComposer apiClient={client} />);

    await screen.findByRole("combobox", { name: "Image Model" });
    await user.click(screen.getByRole("button", { name: /Create story draft/i }));
    const negative = screen.getByRole("textbox", { name: "Scene 1 negative prompt" });
    await user.type(negative, "avoid blur");
    const generate = screen.getByRole("button", { name: /Generate all scenes/i });
    expect(generate).toBeDisabled();
    const confirmation = screen.getByRole("checkbox", { name: "Confirm metered generation" });
    await user.click(confirmation);
    expect(generate).toBeEnabled();
    await user.click(generate);

    await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(3));
    expect(createGeneration.mock.calls[0][0]).toEqual(expect.objectContaining({ acceptMeteredGeneration: true, generationSettings: { quality: "medium" } }));
    expect(createGeneration.mock.calls[0][0]).not.toHaveProperty("seed");
    expect(confirmation).not.toBeChecked();
  });
});
