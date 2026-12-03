import { describe, expect, it } from "vitest";
import { planMetadataRestore } from "./metadataRestore";
import type { ImageControlSpec, ImageStructuredCapabilities } from "./api/imageGenerationTypes";

const controls: ImageControlSpec[] = [
  { id: "steps", label: "Steps", type: "number", min: 1, max: 28 },
  { id: "scale", label: "Guidance", type: "number", min: 0, max: 50 },
  { id: "sampler", label: "Sampler", type: "select", options: [{ value: "k_euler_ancestral", label: "Euler Ancestral" }, { value: "k_dpmpp_2m", label: "DPM++ 2M" }] },
  { id: "scheduler", label: "Scheduler", type: "select", options: [{ value: "sgm_uniform", label: "SGM Uniform" }] },
  { id: "width", label: "Width", type: "number", min: 256, max: 2048 },
  { id: "height", label: "Height", type: "number", min: 256, max: 2048 },
];
const caps: ImageStructuredCapabilities = { multiCharacter: true, maxCharacterPrompts: 1, characterPositioning: true, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false };
const structuredCaps: ImageStructuredCapabilities = {
  multiCharacter: true,
  maxCharacterPrompts: 3,
  characterPositioning: true,
  characterRegionFallback: true,
  regionalCharacterInpaint: true,
  perCharacterNegativePrompt: true,
  characterActionTags: true,
  imageToImage: true,
  inpaintMode: "native",
  vibeTransfer: true,
  maxVibes: 4,
  alphaOutput: false,
  regionLayout: true,
  regionEdit: true,
  regionOperations: ["create", "keep", "move", "replace", "remove"],
};

describe("planMetadataRestore", () => {
  it("restores only mapped settings and reports everything else", () => {
    const plan = planMetadataRestore({ prompt: "1girl", negative_prompt: "lowres", seed: "42", steps: "40", cfg_scale: "5", sampler: "Euler a", width: 832, height: 1216, model: "animeModel", has_comfy_workflow: true, characters: [{ prompt: "red hair", negative_prompt: "bad hands", position: { x: 0.2, y: 0.5 } }, { prompt: "blue hair" }] }, { controls, capabilities: caps, sizePresets: [{ id: "normal_portrait", label: "Portrait", width: 832, height: 1216 }] });
    expect(plan.prompt).toBe("1girl");
    expect(plan.negativePrompt).toBe("lowres");
    expect(plan.settings).toEqual({ seed: 42, scale: 5, sampler: "k_euler_ancestral" });
    expect(plan.sizePresetId).toBe("normal_portrait");
    expect(plan.characters).toEqual([{ prompt: "red hair", negativePrompt: "", position: { x: 0.2, y: 0.5 } }]);
    expect(plan.restored).toEqual(expect.arrayContaining(["Prompt", "Negative", "Seed", "CFG / Guidance", "Sampler", "Size", "1 character prompt"]));
    expect(plan.skipped).toEqual(expect.arrayContaining([
      "Steps 40 (outside this model's range)",
      "1 extra character prompt(s) (model limit)",
      "Model (identity cannot be verified; keep the selected model)",
      "ComfyUI graph (never restored)",
    ]));
  });

  it("maps an exact catalog sampler label to its opaque option value", () => {
    const plan = planMetadataRestore({ sampler: "euler" }, { controls: [{ id: "sampler", label: "Sampler", type: "select", options: [{ value: "sam_c524opaque", label: "euler" }] }] });
    expect(plan.settings).toEqual({ sampler: "sam_c524opaque" });
    expect(plan.skipped).toEqual([]);
  });

  it("does not claim restoration when the model lacks the control", () => {
    const plan = planMetadataRestore({ steps: 20, sampler: "unknown_sampler", width: 777, height: 555, character_prompts: ["a"] }, { controls: [], capabilities: undefined, sizePresets: [] });
    expect(plan.settings).toEqual({});
    expect(plan.restored).toEqual([]);
    expect(plan.skipped).toEqual([
      "Steps (not adjustable for this model)",
      "Sampler “unknown_sampler” (not available for this model)",
      "Size 777×555 (no matching size preset; choose a size manually)",
      "1 character prompt(s) (this model has no character prompts)",
    ]);
  });

  it("restores an explicit empty negative and direct dimensions when no size preset matches", () => {
    const plan = planMetadataRestore({ negative_prompt: "", seed: 7301005, cfg: 5.5, sampler_name: "DPM++ 2M", scheduler: "sgm_uniform", width: 1536, height: 1280, model_selection_id: "ims_nya" }, { controls, capabilities: undefined, sizePresets: [] });
    expect(plan.negativePrompt).toBe("");
    expect(plan.settings).toEqual({ seed: 7301005, scale: 5.5, sampler: "k_dpmpp_2m", scheduler: "sgm_uniform", width: 1536, height: 1280 });
    expect(plan.modelSelectionId).toBe("ims_nya");
    expect(plan.restored).toEqual(expect.arrayContaining(["Negative", "Seed", "CFG / Guidance", "Sampler", "Scheduler", "Size"]));
  });

  it("restores FLUX3 upsampler/refine controls with exact ON/OFF values", () => {
    const fluxControls: ImageControlSpec[] = [
      { id: "prompt_upsampling_enabled", label: "Prompt upsampling", type: "boolean", defaultValue: true },
      { id: "prompt_upsampler_model", label: "Prompt upsampler model", type: "select", options: [{ value: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", label: "Official W4A8" }] },
      { id: "face_refine_enabled", label: "Face refine", type: "boolean", defaultValue: false },
      { id: "hand_refine_enabled", label: "Hand refine", type: "boolean", defaultValue: false },
    ];
    const plan = planMetadataRestore({
      prompt_upsampling_enabled: false,
      prompt_upsampler_model: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
      face_refine_enabled: true,
      hand_refine_enabled: false,
    }, { controls: fluxControls });
    expect(plan.settings).toEqual({ prompt_upsampling_enabled: false, prompt_upsampler_model: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", face_refine_enabled: true, hand_refine_enabled: false });
    expect(plan.promptUpsamplingState).toBe("disabled");
  });

  it("does not infer a legacy History expansion when the upsampler flag is absent", () => {
    const controls: ImageControlSpec[] = [{ id: "prompt_upsampling_enabled", label: "Prompt upsampling", type: "boolean", defaultValue: true }];
    const plan = planMetadataRestore({ history_projection: true, prompt: "short source", expanded_prompt: "long worker receipt" }, { controls });
    expect(plan.prompt).toBe("short source");
    expect(plan.expandedPrompt).toBe("long worker receipt");
    expect(plan.settings).toEqual({ prompt_upsampling_enabled: false });
    expect(plan.promptUpsamplingState).toBe("unknown");
    expect(plan.skipped).toContain("Prompt upsampling (History flag missing; disabled to avoid double expansion)");
  });

  it("restores declared BFL controls without accepting undeclared provider fields", () => {
    const bflControls: ImageControlSpec[] = [
      { id: "grounding", label: "Grounding", type: "boolean" },
      { id: "safety_tolerance", label: "Safety tolerance", type: "number", min: 0, max: 6 },
      { id: "output_format", label: "Output format", type: "select", options: [{ value: "png", label: "PNG" }] },
    ];
    const plan = planMetadataRestore({ grounding: true, safety_tolerance: 2, output_format: "png", provider_api_key: "drop" }, { controls: bflControls, capabilities: undefined, sizePresets: [] });
    expect(plan.settings).toEqual({ grounding: true, safety_tolerance: 2, output_format: "png" });
    expect(plan.skipped).toEqual([]);
  });

  it("restores the typed image save branch without treating it as a model control", () => {
    const plan = planMetadataRestore({ image_save: { format: "jpeg", quality: 72, jpeg_background: "#ffccaa" }, quality: 0 }, { controls: [{ id: "quality", label: "Provider quality", type: "select", options: [{ value: "high", label: "High" }] }] });
    expect(plan.imageSave).toEqual({ format: "jpeg", quality: 72, jpegBackground: "#ffccaa" });
    expect(plan.settings).toEqual({});
    expect(plan.restored).toContain("Image save");
  });

  it("restores only LoRAs still present in the current catalog and keeps unknown rows visible", () => {
    const plan = planMetadataRestore({ processing: { steps: 20 }, loras: [{ adapter_id: "wad_live123456", strength: 0.8 }, { adapter_id: "wad_missing123456", strength: 1 }] }, { controls, loraOptions: [{ adapterId: "wad_live123456", label: "style/live.safetensors" }] });
    expect(plan.settings.steps).toBe(20);
    expect(plan.loras).toEqual([{ adapterId: "wad_live123456", strength: 0.8 }]);
    expect(plan.skipped).toContain("LoRA wad_missing123456 (not available in current catalog)");
  });

  it("restores an explicit disabled LoRA while keeping omitted enabled backward compatible", () => {
    const plan = planMetadataRestore({
      loras: [{ adapter_id: "wad_live123456", strength: 0.7, enabled: false }],
    }, { controls, loraOptions: [{ adapterId: "wad_live123456", label: "MOSS latest" }] });
    expect(plan.loras).toEqual([{ adapterId: "wad_live123456", strength: 0.7, enabled: false }]);
    const legacy = planMetadataRestore({
      loras: [{ adapter_id: "wad_live123456", strength: 1 }],
    }, { controls, loraOptions: [{ adapterId: "wad_live123456", label: "MOSS base" }] });
    expect(legacy.loras).toEqual([{ adapterId: "wad_live123456", strength: 1 }]);
  });

  it("keeps an explicit empty LoRA list distinct from an unknown LoRA field", () => {
    expect(planMetadataRestore({ loras: [] }, { controls: [], loraOptions: [] }).loras).toEqual([]);
    expect(planMetadataRestore({}, { controls: [], loraOptions: [] }).loras).toBeUndefined();
  });

  it("restores recommendation switches only for current LoRA inventory", () => {
    const plan = planMetadataRestore({ recommendation_switches: { model: { promptEnabled: true }, loras: { wad_live123456: { settingsEnabled: true }, wad_missing123456: { promptEnabled: true } } } }, { controls, loraOptions: [{ adapterId: "wad_live123456", label: "Live" }] });
    expect(plan.recommendationSwitches).toEqual({ model: { promptEnabled: true }, loras: { wad_live123456: { settingsEnabled: true } } });
    expect(plan.skipped).toContain("LoRA recommendation wad_missing123456 (not available in current catalog)");
  });

  it("restores declared quality lanes including the postprocess mosaic switch", () => {
    const qualityControls: ImageControlSpec[] = [
      { id: "hires_enabled", label: "Latent Hires", type: "boolean" },
      { id: "hires_steps", label: "Hires steps", type: "number", min: 1, max: 50 },
      { id: "controlnet_strength", label: "Pose strength", type: "number", min: 0, max: 1 },
      { id: "auto_mosaic_enabled", label: "Auto mosaic", type: "boolean" },
    ];
    const plan = planMetadataRestore({ processing: { hires_enabled: true, hires_steps: 20, controlnet_strength: 0.35, auto_mosaic_enabled: false } }, { controls: qualityControls });
    expect(plan.settings).toEqual({ hires_enabled: true, hires_steps: 20, controlnet_strength: 0.35, auto_mosaic_enabled: false });
    expect(plan.restored).toEqual(expect.arrayContaining(["Latent Hires", "Hires steps", "Pose strength", "Auto mosaic"]));
  });

  it("restores the Kaloscope style strength only within the declared range", () => {
    const styleControls: ImageControlSpec[] = [{ id: "style_strength", label: "Style strength", type: "number", min: 0, max: 1 }];
    expect(planMetadataRestore({ processing: { style_strength: 0.6 } }, { controls: styleControls }).settings).toEqual({ style_strength: 0.6 });
    expect(planMetadataRestore({ processing: { style_strength: 2 } }, { controls: styleControls }).settings).toEqual({});
    expect(planMetadataRestore({ processing: { style_strength: 0.6 } }, { controls: [] }).settings).toEqual({});
  });

  it("restores regional local refine ON/OFF values only when the catalog declares them", () => {
    const regionalControls: ImageControlSpec[] = [
      { id: "regional_local_refine_enabled", label: "Regional local refine", type: "boolean" },
      { id: "regional_local_refine_denoise", label: "Regional local refine denoise", type: "number", min: 0, max: 1, step: 0.05 },
    ];
    expect(planMetadataRestore({ regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 }, { controls: regionalControls }).settings).toEqual({ regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 });
    expect(planMetadataRestore({ regional_local_refine_enabled: false, regional_local_refine_denoise: 0 }, { controls: regionalControls }).settings).toEqual({ regional_local_refine_enabled: false, regional_local_refine_denoise: 0 });
    expect(planMetadataRestore({}, { controls: regionalControls }).settings).toEqual({});
  });

  it("restores the whole structured envelope without flattening character prompts into the common prompt", () => {
    const plan = planMetadataRestore({
      prompt: "shared neutral scene",
      image_semantics: {
        characters: [
          { label: "left", prompt: "left character", negative_prompt: "", position: { x: 0.25, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } },
          { label: "middle", prompt: "middle character", negative_prompt: "", position: { x: 0.5, y: 0.5 }, region: { x: 0.25, y: 0, width: 0.5, height: 1 } },
          { label: "right", prompt: "right character", negative_prompt: "", position: { x: 0.75, y: 0.5 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } },
        ],
        preserve_character_order: true,
        image_to_image: null,
        inpaint: null,
        vibes: [],
      },
    }, { controls: [], capabilities: structuredCaps });

    expect(plan.prompt).toBe("shared neutral scene");
    expect(plan.imageSemantics?.characters).toHaveLength(3);
    expect(plan.imageSemantics?.characters[1]?.region).toEqual({ x: 0.25, y: 0, width: 0.5, height: 1 });
    expect(plan.characters).toBeUndefined();
    expect(plan.restored).toContain("Structured image semantics");
  });

  it("keeps malformed semantics unknown and preserves explicit empty semantics for clearing", () => {
    const malformed = planMetadataRestore({
      prompt: "shared scene",
      image_semantics: { characters: [{ prompt: "left" }], preserve_character_order: "bad", vibes: [] },
    }, { controls: [], capabilities: structuredCaps });
    expect(malformed.imageSemantics).toBeUndefined();
    expect(malformed.characters).toBeUndefined();
    expect(malformed.skipped).toContain("Structured image semantics (missing or malformed; existing structured inputs were preserved)");

    const empty = planMetadataRestore({
      prompt: "shared scene",
      image_semantics: { characters: [], preserve_character_order: true, image_to_image: null, inpaint: null, vibes: [] },
    }, { controls: [], capabilities: structuredCaps });
    expect(empty.imageSemantics).toEqual({ characters: [], preserveCharacterOrder: true, vibes: [] });
    expect(empty.restored).toContain("Structured image semantics");
  });

  it("does not restore a region plan when the selected model lacks region capability", () => {
    const plan = planMetadataRestore({
      image_semantics: {
        characters: [], preserve_character_order: true, image_to_image: null, inpaint: null, vibes: [],
        region_plan: { schema_version: 1, kind: "layout", target_aspect_ratio: "1:1", regions: [{ region_id: "region_left", operation: "create", description: "left area", target_box: { x: 0, y: 0, width: 0.5, height: 1 } }] },
      },
    }, { controls: [], capabilities: { ...structuredCaps, regionLayout: false, regionEdit: false, regionOperations: [] } });
    expect(plan.imageSemantics).toBeUndefined();
    expect(plan.skipped[0]).toMatch(/region plan|region layout|Structured image semantics/i);
  });

  it("does not subtract unknown recommendation text from an actual prompt", () => {
    const plan = planMetadataRestore({ actual_prompt: "free draft, unknown recommendation tag", actual_negative_prompt: "draft negative, unknown" }, { controls: [] });
    expect(plan.prompt).toBeUndefined();
    expect(plan.negativePrompt).toBeUndefined();
    expect(plan.skipped).toEqual(expect.arrayContaining([
      "Actual prompt (raw draft is unavailable; existing Create draft was preserved)",
      "Actual negative prompt (raw draft is unavailable; existing Create draft was preserved)",
    ]));
  });

  it("restores immutable recommendation Preset pins without adding resource identity", () => {
    const plan = planMetadataRestore({ recommendation_preset_refs: [{ preset_id: "pst_recommendation_1", preset_revision: 3, preset_revision_id: "psr_recommendation_1", checksum: "a".repeat(64) }] }, { controls: [] });
    expect(plan.recommendationPresetRefs).toEqual([{ presetId: "pst_recommendation_1", presetRevision: 3, presetRevisionId: "psr_recommendation_1", presetChecksum: "a".repeat(64) }]);
  });
});

describe("reference adapter history", () => {
  const referenceControls: ImageControlSpec[] = [
    { id: "reference_mode", label: "Reference mode", type: "select", options: [{ value: "inpaint", label: "Inpaint" }] },
    { id: "reference_patch_id", label: "Reference adapter", type: "select", options: [{ value: "anima_kawai_inpaint_lllite", label: "Kawai inpaint" }, { value: "anima_lllite_v1", label: "Anytest" }] },
    { id: "reference_strength", label: "Reference strength", type: "range", min: 0, max: 2 },
    { id: "reference_start_percent", label: "Reference start", type: "number", min: 0, max: 1 },
    { id: "reference_end_percent", label: "Reference end", type: "number", min: 0, max: 1 },
  ];
  it("keeps the retired ID without catalog support instead of silently upgrading it", () => {
    const metadata = Object.freeze({ reference_patch_id: "anima_lllite_inpaint_v2" });
    const plan = planMetadataRestore(metadata, { controls: [] });
    expect(plan.settings).toEqual(metadata);
    expect(plan.restored.join(" ")).toMatch(/retired; select a current adapter/);
  });
  it.each(["anima_kawai_inpaint_lllite", "anima_lllite_v1"])("restores all five declared controls for %s", (patchId) => {
    const metadata = { reference_mode: "inpaint", reference_patch_id: patchId, reference_strength: 0.65, reference_start_percent: 0.1, reference_end_percent: 0.9 };
    expect(planMetadataRestore(metadata, { controls: referenceControls }).settings).toEqual(metadata);
  });
  it("never restores server provenance, even as forged scalar controls", () => {
    const forged = { reference_patch_identity: { patch_id: "anima_kawai_inpaint_lllite" }, referencePatchIdentity: "forged", reference_patch_sha256: "a".repeat(64), referencePatchSha256: "b".repeat(64), reference_patch_revision: "a".repeat(40), referencePatchRevision: "b".repeat(40) };
    const forgedControls: ImageControlSpec[] = Object.keys(forged).map(id => ({ id, label: id, type: "text" }));
    expect(planMetadataRestore(forged, { controls: forgedControls }).settings).toEqual({});
    expect(planMetadataRestore({}, { controls: referenceControls }).settings).toEqual({});
  });
});
