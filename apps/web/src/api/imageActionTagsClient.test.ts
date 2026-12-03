import { describe, expect, it, vi } from "vitest";
import { createHttpImageGenerationApiClient, mapImageGenerationSnapshot } from "./imageGenerationClient";

describe("image action tag request wiring", () => {
  it("keeps the typed action-tag array in the image_semantics wire envelope", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ run_id: "run_action_tags", status: "queued" }), { status: 202 }));
    const api = createHttpImageGenerationApiClient({ fetchImpl });

    await api.createGeneration({
      prompt: "two characters",
      inputAssetIds: [],
      imageModelSelectionId: "ims_novelai_actions",
      imageSemantics: {
        characters: [{ prompt: "girl", actionTags: ["source#smiling", "target#pointing"] }],
        preserveCharacterOrder: true,
        vibes: [],
      },
      idempotencyKey: "action-tags-wire-test",
    });

    const body = JSON.parse(String(fetchImpl.mock.calls[0][1]?.body)) as { image_semantics: { characters: Array<Record<string, unknown>> } };
    expect(body.image_semantics.characters[0]).toMatchObject({
      prompt: "girl",
      action_tags: ["source#smiling", "target#pointing"],
    });
  });

  it("wires recommendation preset refs and explicit switches on normal requests", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ run_id: "run_recommendations", status: "queued" }), { status: 202 }));
    const api = createHttpImageGenerationApiClient({ fetchImpl });

    await api.createGeneration({
      prompt: "recommended",
      inputAssetIds: [],
      imageModelSelectionId: "ims_recommendation",
      recommendationPresetRefs: [{ presetId: "pst_recommendation", presetRevisionId: "psr_recommendation" }],
      recommendationSwitches: {
        model: { settingsEnabled: true, promptEnabled: false },
        loras: { "wad_recommendation": { settingsEnabled: false, promptEnabled: true } },
      },
      idempotencyKey: "recommendation-wire-test",
    });

    const body = JSON.parse(String(fetchImpl.mock.calls[0][1]?.body)) as { recommendation_preset_refs: unknown[]; recommendation_switches: Record<string, unknown> };
    expect(body.recommendation_preset_refs).toEqual([{ preset_id: "pst_recommendation", preset_revision_id: "psr_recommendation" }]);
    expect(body.recommendation_switches).toEqual({
      model: { settings_enabled: true, prompt_enabled: false },
      loras: { "wad_recommendation": { settings_enabled: false, prompt_enabled: true } },
    });
  });

  it("maps public LoRA, recommendation trace, and postprocess snapshot fields", () => {
    const snapshot = mapImageGenerationSnapshot({
      model_selection_id: "ims_snapshot",
      settings: { steps: 24 },
      lora_selections: [{ adapter_id: "wad_recommendation", strength: 0.8, settings_enabled: true }],
      recommendation_trace: [{ resource_kind: "lora", resource_id: "wad_recommendation", revision: "r1", settings_applied: { cfg: 6 }, ignored_reasons: [] }],
      image_postprocess: { operation: "auto_mosaic", status: "applied", detector: "71_ManualImageCensor", preset_id: "default", block_size: 16, step_order: ["generate", "auto_mosaic"] },
    });
    expect(snapshot).toMatchObject({
      modelSelectionId: "ims_snapshot",
      loraSelections: [{ adapterId: "wad_recommendation", strength: 0.8, settingsEnabled: true }],
      lora_1_id: "wad_recommendation",
      lora_1_strength: 0.8,
      recommendationTrace: [{ resourceKind: "lora", resourceId: "wad_recommendation", revision: "r1", settingsApplied: { cfg: 6 } }],
      postprocess: { operation: "auto_mosaic", status: "applied", detector: "71_ManualImageCensor", presetId: "default", blockSize: 16 },
    });
    expect(mapImageGenerationSnapshot({ settings: {} })).toBeUndefined();
  });

  it("rejects action tags after a local capability projection is loaded", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url) => {
      if (String(url).endsWith("/api/v1/image-generation/catalog")) {
        return new Response(JSON.stringify({ selections: [{ image_model_selection_id: "ims_local", label: "Local", available: true, structured_capabilities: { multi_character: true, max_character_prompts: 3, character_positioning: true, per_character_negative_prompt: true, character_action_tags: false, inpaint_mode: "unsupported", vibe_transfer: false, max_vibes: 0, image_to_image: false, alpha_output: false } }] }), { status: 200 });
      }
      return new Response(JSON.stringify({ run_id: "run_local_actions", status: "queued" }), { status: 202 });
    });
    const api = createHttpImageGenerationApiClient({ fetchImpl });
    await api.getImageGenerationCatalog!();

    await expect(api.createGeneration({
      prompt: "local",
      inputAssetIds: [],
      imageModelSelectionId: "ims_local",
      imageSemantics: { characters: [{ prompt: "girl", actionTags: ["source#smiling"] }], preserveCharacterOrder: true, vibes: [] },
      idempotencyKey: "local-action-reject",
    })).rejects.toThrow(/does not support NovelAI action tags/);
  });
});
