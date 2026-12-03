import { describe, expect, it, vi } from "vitest";
import { createFakeImageGenerationApiClient, createHttpImageGenerationApiClient, mapImageGenerationSnapshot, mapImageGenerationHistorySemantics, normalizeImageGenerationJob } from "./imageGenerationClient";
import { snakeImageSemantics } from "./imageGenerationSemantics";
import { IMAGE_GENERATION_PROMPT_MAX_LENGTH, normalizeImageSaveSettings } from "./imageGenerationTypes";
import { RETIRED_ANIMA_INPAINT_REFERENCE_ID, RETIRED_IMAGE_REFERENCE_REASON } from "./imageReferenceSettings";

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("semantic image-generation client", () => {
  it("preserves Role Ref KV history image roles and rejects incomplete role maps", () => {
    const raw = { settings: { reference_mode: "anima_role_ref_kv_sdpose", reference_role_ref_kv_strength: 0.8 }, input_asset_ids: ["ast_character", "ast_pose"], attachment_roles: { ast_character: "reference", ast_pose: "pose_structure" }, input_asset_checksums: { ast_character: "a".repeat(64), ast_pose: "b".repeat(64) } };
    expect(mapImageGenerationSnapshot(raw)).toMatchObject({ settings: raw.settings, inputAssetIds: raw.input_asset_ids, attachmentRoles: raw.attachment_roles, inputAssetChecksums: raw.input_asset_checksums });
    expect(mapImageGenerationSnapshot({ ...raw, attachment_roles: { ast_character: "reference" } })).not.toHaveProperty("inputAssetIds");
    expect(mapImageGenerationSnapshot({ ...raw, input_asset_checksums: { ast_character: "a".repeat(64) } })).not.toHaveProperty("inputAssetIds");
  });
  it("round-trips precise reference settings and rejects incompatible history", () => {
    const value = { characters: [], preserveCharacterOrder: true, vibes: [], preciseReferences: [{ assetId: "ast_1", mode: "style" as const, strength: 0.42, fidelity: 0.73 }] };
    const wire = snakeImageSemantics(value)!;
    expect(wire.precise_references).toEqual([{ asset_id: "ast_1", mode: "style", strength: 0.42, fidelity: 0.73 }]);
    expect(mapImageGenerationHistorySemantics(wire)?.preciseReferences).toEqual(value.preciseReferences);
    expect(mapImageGenerationHistorySemantics({ ...wire, vibes: [{ asset_id: "ast_2", information_extracted: 1, strength: 1 }] })).toBeUndefined();
    expect(mapImageGenerationHistorySemantics({ ...wire, precise_references: [{ asset_id: "ast_1", mode: "invalid" }] })).toBeUndefined();
  });
  it("round-trips V5 costume references and outfit toggles", () => {
    const value = { characters: [], preserveCharacterOrder: true, vibes: [], preciseReferences: [
      { assetId: "ast_1", mode: "costume" as const, strength: 4.5, fidelity: 1 },
      { assetId: "ast_2", mode: "character" as const, strength: 2, fidelity: 1, preferSameOutfit: true },
    ] };
    const wire = snakeImageSemantics(value)!;
    expect(mapImageGenerationHistorySemantics(wire)?.preciseReferences).toEqual(value.preciseReferences);
    expect(mapImageGenerationHistorySemantics({ ...wire, precise_references: [{ asset_id: "ast_1", strength: 6 }] })).toBeUndefined();
  });
  const referenceSettings = Object.freeze({ reference_mode: "inpaint", reference_patch_id: RETIRED_ANIMA_INPAINT_REFERENCE_ID, reference_strength: 0.7, reference_start_percent: 0, reference_end_percent: 1 });
  const referenceIdentity = Object.freeze({ patch_id: "anima_kawai_inpaint_lllite", sha256: "Ab".repeat(32), revision: "Cd".repeat(20), filename: "reference-fixture.safetensors", byte_size: 1234, cond_in_channels: 4, inpaint_masked_input: true });

  it("preserves server quality availability and descriptive reasons on catalog controls", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ selections: [{ image_model_selection_id: "ims_quality", label: "Quality", available: true, controls: [{ control_id: "face_detailer_enabled", label: "Face detailer", control_type: "boolean", default: false, availability: { feature: "face_detailer", available: false, issues: ["model_missing"] } }] }] }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    const catalog = await client.getImageGenerationCatalog!();
    expect(catalog.selections[0]?.controls[0]).toMatchObject({ id: "face_detailer_enabled", availability: { available: false, issues: [{ message: "model_missing" }] } });
  });

  it("maps selection-level snake_case quality_availability for independent quality lanes", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ selections: [{
      image_model_selection_id: "ims_quality_map",
      label: "SDXL quality",
      available: true,
      controls: [{ control_id: "hires_enabled", label: "Latent Hires", control_type: "boolean", default: false }],
      quality_availability: {
        hires: { feature: "hires", available: true, issues: [], reason: "" },
        face_detailer: { feature: "face_detailer", available: false, issues: ["model_missing"], reason: "Face detector is not installed." },
      },
    }] }));
    const catalog = await createHttpImageGenerationApiClient({ fetchImpl }).getImageGenerationCatalog!();
    expect(catalog.selections[0]?.qualityAvailability).toEqual({
      hires: { feature: "hires", available: true },
      face_detailer: { feature: "face_detailer", available: false, issues: ["model_missing"], reason: "Face detector is not installed." },
    });
  });

  it("旧参照IDを含む5項目を履歴から忠実に復元する", () => {
    const raw = Object.freeze({ settings: referenceSettings });
    const snapshot = mapImageGenerationSnapshot(raw);
    expect(snapshot?.settings).toEqual(referenceSettings);
    expect(snapshot?.settings).not.toBe(referenceSettings);
    expect(snapshot).not.toHaveProperty("referencePatchIdentity");
    expect(raw.settings.reference_patch_id).toBe("anima_lllite_inpaint_v2");
  });

  it("HTTPとfakeの新規生成、Scenario生成・再生成は旧IDを通信前に拒否する", async () => {
    const fetchImpl = vi.fn<typeof fetch>();
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    const input = { prompt: "legacy reference", inputAssetIds: [], generationSettings: referenceSettings, idempotencyKey: "legacy-reference" };
    const expected = { status: 422, code: "invalid_request", message: RETIRED_IMAGE_REFERENCE_REASON };
    await expect(client.createGeneration(input)).rejects.toMatchObject(expected);
    await expect(createFakeImageGenerationApiClient().createGeneration(input)).rejects.toMatchObject(expected);
    await expect(client.generateScenario!("scn_legacy", { generationSettings: referenceSettings })).rejects.toMatchObject(expected);
    await expect(client.regenerateScenarioScene!("scn_legacy", 1, { generationSettings: referenceSettings })).rejects.toMatchObject(expected);
    expect(fetchImpl).not.toHaveBeenCalled();
    expect(referenceSettings.reference_patch_id).toBe("anima_lllite_inpaint_v2");
  });

  it.each(["anima_kawai_inpaint_lllite", "anima_lllite_v1"])("明示選択した現行adapterのIDを保持し通常生成・Scenarioから予約claimを除く: %s", async (patchId) => {
    const settings = Object.freeze({ ...referenceSettings, reference_patch_id: patchId, steps: 20, reference_patch_identity: "forged", referencePatchIdentity: "forged", reference_patch_sha256: "a".repeat(64), referencePatchSha256: "b".repeat(64), reference_patch_revision: "a".repeat(40), referencePatchRevision: "b".repeat(40), reference_patch_identity_claim: "forged", referencePatchRevisionHint: "forged" });
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_current", status: "queued" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({ prompt: "current reference", inputAssetIds: [], generationSettings: settings, idempotencyKey: "current-reference" });
    await client.generateScenario!("scn_current", { generationSettings: settings });
    await client.regenerateScenarioScene!("scn_current", 1, { generationSettings: settings });
    expect(fetchImpl).toHaveBeenCalledTimes(3);
    for (const [, init] of fetchImpl.mock.calls) {
      const body = JSON.parse(String(init?.body));
      expect(body.generation_settings).toEqual({ ...referenceSettings, reference_patch_id: patchId, steps: 20 });
      expect(body).not.toHaveProperty("reference_patch_identity");
    }
    expect(settings.referencePatchRevisionHint).toBe("forged");
    await expect(createFakeImageGenerationApiClient().createGeneration({ prompt: "current reference", inputAssetIds: [], generationSettings: settings, idempotencyKey: "current-reference-fake" })).resolves.toMatchObject({ status: "queued" });
  });

  it("top-levelの記録済みidentityだけを設定とは別に保持し余分な情報を捨てる", () => {
    const settings = { ...referenceSettings, reference_patch_id: referenceIdentity.patch_id, reference_patch_identity: referenceIdentity, referencePatchSha256: "forged" };
    const snapshot = mapImageGenerationSnapshot({ settings, reference_patch_identity: { ...referenceIdentity, raw_path: "private", workflow: {} } });
    expect(snapshot?.referencePatchIdentity).toEqual({ patchId: referenceIdentity.patch_id, sha256: referenceIdentity.sha256, revision: referenceIdentity.revision, filename: referenceIdentity.filename, byteSize: 1234, condInChannels: 4, inpaintMaskedInput: true });
    expect(snapshot?.settings).toEqual({ ...referenceSettings, reference_patch_id: referenceIdentity.patch_id });
    expect(mapImageGenerationSnapshot({ settings, referencePatchIdentity: snapshot?.referencePatchIdentity })).toEqual(snapshot);
    expect(mapImageGenerationSnapshot({ settings })).not.toHaveProperty("referencePatchIdentity");
    expect(settings.reference_patch_identity).toBe(referenceIdentity);
  });

  it.each([
    { sha256: "invalid" }, { revision: "invalid" }, { filename: "../private.safetensors" },
    { byte_size: 0 }, { cond_in_channels: 3 }, { inpaint_masked_input: false },
    { patch_id: "anima_lllite_v1" }, {},
  ])("不正・不完全・不一致のtop-level identityは未記録のままにする: %j", (invalid) => {
    const reference_patch_identity = Object.keys(invalid).length ? { ...referenceIdentity, ...invalid } : {};
    const snapshot = mapImageGenerationSnapshot({ settings: { ...referenceSettings, reference_patch_id: referenceIdentity.patch_id }, reference_patch_identity });
    expect(snapshot).not.toHaveProperty("referencePatchIdentity");
  });

  it.each([undefined, null, 0, 73031003])("preserves only an explicitly reported image Run seed: %s", (seed) => {
    expect(normalizeImageGenerationJob({ run_id: "run_seed_receipt", status: "succeeded", seed }).seed).toBe(seed ?? undefined);
  });

  it.each(["generation_failed", "auto_mosaic_detection_failed", "auto_mosaic_apply_failed"])("maps safe terminal image error code without provider details: %s", (errorCode) => {
    expect(normalizeImageGenerationJob({ run_id: "run_error_code", status: "failed", progress: 0.42, error_code: errorCode, message: "raw provider detail" })).toMatchObject({ errorCode, progress: 42 });
    expect(normalizeImageGenerationJob({ run_id: "run_unknown_error_code", status: "failed", error_code: "provider_secret_detail" }).errorCode).toBeUndefined();
  });

  it("maps only the safe immutable generation snapshot and drops raw execution fields", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_snapshot_receipt",
      status: "succeeded",
      output_asset_ids: ["ast_snapshot_receipt"],
      output_version_ids: ["outv_snapshot_receipt"],
      generation_snapshot: {
        model_selection_id: "ims_nya_snapshot",
        preset_ids: ["pst_nya_snapshot", "raw-not-a-preset"],
        prompt: "safe prompt",
        negative_prompt: "safe negative",
        settings: { seed: 7301005, steps: 30, cfg: 5.5, sampler_name: "dpmpp_2m_sde_gpu", scheduler: "sgm_uniform", width: 1536, height: 1280, provider_model_id: "must-not-cross" },
        workflow_graph: { path: "C:/private/graph.json" },
      },
    });

    expect(job.generationSnapshot).toEqual({
      modelSelectionId: "ims_nya_snapshot",
      presetIds: ["pst_nya_snapshot"],
      prompt: "safe prompt",
      negativePrompt: "safe negative",
      settings: { seed: 7301005, steps: 30, cfg: 5.5, sampler_name: "dpmpp_2m_sde_gpu", scheduler: "sgm_uniform", width: 1536, height: 1280 },
    });
    expect(normalizeImageGenerationJob({ run_id: "run_snapshot_empty", status: "succeeded", generation_snapshot: { preset_ids: [], settings: { seed: 5 } } }).generationSnapshot?.presetIds).toEqual([]);
  });

  it("maps image_save separately from provider quality in immutable History", () => {
    const snapshot = mapImageGenerationSnapshot({ settings: { quality: "high" }, image_save: { format: "jpeg", quality: 72, jpeg_background: "#ffccaa" } });
    expect(snapshot?.imageSave).toEqual({ format: "jpeg", quality: 72, jpegBackground: "#ffccaa" });
    expect(snapshot?.settings).toEqual({ quality: "high" });
  });

  it("restores WebP quality from History and supplies the WebP-specific default when omitted", () => {
    const snapshot = mapImageGenerationSnapshot({ settings: { quality: "high" }, image_save: { format: "webp", quality: 85 } });
    expect(snapshot?.imageSave).toEqual({ format: "webp", quality: 85, jpegBackground: "#ffffff" });
    expect(snapshot?.settings).toEqual({ quality: "high" });
    expect(normalizeImageSaveSettings({ format: "webp" })).toEqual({ format: "webp", quality: 85, jpegBackground: "#ffffff" });
  });

  it("maps the worker-attested FLUX3 prompt receipt without treating expansion as the source prompt", () => {
    const snapshot = mapImageGenerationSnapshot({
      prompt: "short source",
      generation_result: {
        flux3_klein: {
          original_prompt: "short source",
          expanded_prompt: "worker expanded caption",
          prompt_upsampling_enabled: true,
          prompt_upsampler_model: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
          status: "captured",
        },
      },
      settings: { prompt_upsampling_enabled: true, face_refine_enabled: false, hand_refine_enabled: true, workflow_version_id: "wfv_flux3_receipt" },
    });
    expect(snapshot).toMatchObject({ originalPrompt: "short source", expandedPrompt: "worker expanded caption", promptUpsamplingEnabled: true, promptUpsamplerModel: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors", settings: { prompt_upsampling_enabled: true, face_refine_enabled: false, hand_refine_enabled: true } });
    expect(snapshot?.prompt).toBe("short source");
  });

  it("keeps safe catalog labels and variant names for History without raw execution fields", () => {
    const snapshot = mapImageGenerationSnapshot({
      image_selection: { label: "FLUX3 Image Klein · Distilled", family_label: "FLUX3 Image Klein", engine_label: "ComfyUI Local", variant_label: "Distilled" },
      settings: { steps: 8, cfg: 1.5, seed: 7, width: 1024, height: 1024, workflow: "private" },
      graph: { nodes: [] },
    });
    expect(snapshot).toMatchObject({ modelLabel: "FLUX3 Image Klein · Distilled", familyLabel: "FLUX3 Image Klein", engineLabel: "ComfyUI Local", modelVariant: "Distilled", settings: { steps: 8, cfg: 1.5, seed: 7, width: 1024, height: 1024 } });
    expect(JSON.stringify(snapshot)).not.toContain("workflow");
    expect(JSON.stringify(snapshot)).not.toContain("graph");
  });

  it("maps server LoRA default strength and preserves explicit disabled snapshot rows", () => {
    const snapshot = mapImageGenerationSnapshot({
      model_selection_id: "ims_moss_dmd",
      settings: { steps: 8, cfg: 1 },
      lora_selections: [{ adapter_id: "wad_moss_latest", strength: 0.7, enabled: false }],
    });
    expect(snapshot?.loraSelections).toEqual([{ adapterId: "wad_moss_latest", strength: 0.7, enabled: false }]);
    expect(snapshot?.lora_1_enabled).toBe(false);
    const legacy = mapImageGenerationSnapshot({
      settings: {},
      lora_selections: [{ adapter_id: "wad_moss_base", strength: 1 }],
    });
    expect(legacy?.loraSelections).toEqual([{ adapterId: "wad_moss_base", strength: 1, enabled: true }]);
  });

  it("projects the catalog default_strength field without accepting an invalid value", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({
      selections: [{
        image_model_selection_id: "ims_moss_dmd",
        label: "MOSS-Image SFT · 8-step DMD",
        available: true,
        lora_selection_required: true,
        lora_options: [
          { adapter_id: "wad_moss_base", label: "lora.safetensors", default_strength: 1 },
          { adapter_id: "wad_moss_latest", label: "lora_latest.safetensors", default_strength: 0.7 },
          { adapter_id: "wad_invalid12345678", label: "invalid", default_strength: 8 },
        ],
      }],
    }));
    const catalog = await createHttpImageGenerationApiClient({ fetchImpl }).getImageGenerationCatalog!();
    const options = catalog.selections[0]?.loraOptions ?? [];
    expect(options).toHaveLength(3);
    expect(options.slice(0, 2)).toEqual([
      expect.objectContaining({ adapterId: "wad_moss_base", defaultStrength: 1 }),
      expect.objectContaining({ adapterId: "wad_moss_latest", defaultStrength: 0.7 }),
    ]);
    expect(options[2]?.adapterId).toBe("wad_invalid12345678");
    expect(options[2]?.defaultStrength).toBeUndefined();
    expect(catalog.selections[0]?.loraSelectionRequired).toBe(true);
  });

  it("round-trips structured character regions beside the shared prompt", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_structured_history",
      status: "succeeded",
      generation_snapshot: {
        prompt: "shared neutral scene",
        settings: { regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 },
        image_semantics: {
          characters: [
            { label: "left", prompt: "left character", negative_prompt: "", position: { x: 0.25, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } },
            { label: "right", prompt: "right character", negative_prompt: "", position: { x: 0.75, y: 0.5 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } },
          ],
          preserve_character_order: true,
          image_to_image: null,
          inpaint: null,
          vibes: [],
        },
      },
    });

    expect(job.generationSnapshot).toMatchObject({ prompt: "shared neutral scene", settings: { regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 } });
    expect(job.generationSnapshot?.imageSemantics).toEqual({
      characters: [
        { label: "left", prompt: "left character", negativePrompt: "", position: { x: 0.25, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } },
        { label: "right", prompt: "right character", negativePrompt: "", position: { x: 0.75, y: 0.5 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } },
      ],
      preserveCharacterOrder: true,
      vibes: [],
    });
    expect(job.generationSnapshot?.imageSemantics?.characters[0]?.prompt).toBe("left character");
    expect(job.generationSnapshot?.prompt).not.toContain("left character");
  });

  it("keeps inpaint, image-to-image, vibe and region-plan semantics structured", () => {
    const inpaint = mapImageGenerationSnapshot({
      prompt: "masked source",
      settings: {},
      image_semantics: {
        characters: [], preserve_character_order: true, image_to_image: null,
        inpaint: { asset_id: "ast_source_12345678", mask_asset_id: "ast_mask_12345678", add_original_image: false, strength: 0.42 }, vibes: [],
      },
    });
    expect(inpaint?.imageSemantics).toMatchObject({ inpaint: { assetId: "ast_source_12345678", maskAssetId: "ast_mask_12345678", addOriginalImage: false, strength: 0.42 }, characters: [], vibes: [] });

    const imageToImage = mapImageGenerationSnapshot({
      settings: {},
      image_semantics: {
        characters: [], preserve_character_order: true,
        image_to_image: { asset_id: "ast_source_12345678", strength: 0.6, noise: 0.1 }, inpaint: null,
        vibes: [{ asset_id: "ast_vibe_12345678", information_extracted: 0.8, strength: 0.5 }],
      },
    });
    expect(imageToImage?.imageSemantics).toMatchObject({ imageToImage: { assetId: "ast_source_12345678", strength: 0.6, noise: 0.1 }, vibes: [{ assetId: "ast_vibe_12345678", informationExtracted: 0.8, strength: 0.5 }] });

    const regionPlan = mapImageGenerationSnapshot({
      settings: {},
      image_semantics: {
        characters: [], preserve_character_order: true, image_to_image: null, inpaint: null, vibes: [],
        region_plan: { schema_version: 1, kind: "layout", target_aspect_ratio: "1:1", regions: [{ region_id: "region_left", operation: "create", description: "left area", target_box: { x: 0, y: 0, width: 0.5, height: 1 } }] },
      },
    });
    expect(regionPlan?.imageSemantics?.regionPlan).toEqual({ schemaVersion: 1, kind: "layout", targetAspectRatio: "1:1", regions: [{ regionId: "region_left", operation: "create", description: "left area", targetBox: { x: 0, y: 0, width: 0.5, height: 1 } }] });
  });

  it("keeps missing, malformed and explicit-empty semantic envelopes distinct", () => {
    expect(mapImageGenerationSnapshot({ settings: {} })?.imageSemantics).toBeUndefined();
    expect(mapImageGenerationSnapshot({ prompt: "shared scene", settings: {}, image_semantics: { characters: [{ prompt: "left" }], preserve_character_order: "bad", vibes: [] } })?.imageSemantics).toBeUndefined();
    expect(mapImageGenerationSnapshot({ settings: {}, image_semantics: { characters: [], preserve_character_order: true, image_to_image: null, inpaint: null, vibes: [] } })?.imageSemantics).toEqual({ characters: [], preserveCharacterOrder: true, vibes: [] });
  });

  it("keeps invalid action tags, NUL labels and duplicate Vibe assets unknown as whole envelopes", () => {
    const assertUnknown = (imageSemantics: Record<string, unknown>) => {
      const snapshot = mapImageGenerationSnapshot({ prompt: "shared scene", settings: { seed: 7 }, image_semantics: imageSemantics });
      expect(snapshot).toMatchObject({ prompt: "shared scene", settings: { seed: 7 } });
      expect(snapshot?.imageSemantics).toBeUndefined();
    };
    const base = { preserve_character_order: true, image_to_image: null, inpaint: null, vibes: [] };
    assertUnknown({ ...base, characters: [{ prompt: "neutral subject", action_tags: ["bad"] }] });
    assertUnknown({ ...base, characters: [{ label: `left${String.fromCharCode(0)}slot`, prompt: "neutral subject" }] });
    assertUnknown({
      ...base,
      characters: [],
      vibes: [
        { asset_id: "ast_vibe_12345678", information_extracted: 0.8, strength: 0.5 },
        { asset_id: "ast_vibe_12345678", information_extracted: 0.6, strength: 0.4 },
      ],
    });
  });

  it("preserves regional local refine settings, including explicit OFF", () => {
    expect(normalizeImageGenerationJob({
      run_id: "run_regional_refine_snapshot",
      status: "succeeded",
      generation_snapshot: {
        settings: { regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 },
      },
    }).generationSnapshot?.settings).toEqual({ regional_local_refine_enabled: true, regional_local_refine_denoise: 0.25 });
    expect(normalizeImageGenerationJob({
      run_id: "run_regional_refine_off_snapshot",
      status: "succeeded",
      generation_snapshot: { settings: { regional_local_refine_enabled: false, regional_local_refine_denoise: 0 } },
    }).generationSnapshot?.settings).toEqual({ regional_local_refine_enabled: false, regional_local_refine_denoise: 0 });
  });

  it("keeps trusted raw draft prompt fields separate from actual recommendation output", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_recommendation_snapshot",
      status: "succeeded",
      generation_snapshot: {
        prompt: "free draft, recommended tag",
        draft_positive_prompt: "free draft",
        negative_prompt: "actual negative",
        draft_negative_prompt: "draft negative",
        recommendation_trace: [{ resource_kind: "model", resource_id: "ims_model_12345678", effective_prompt_enabled: true, positive_overlay: "recommended tag", settings_applied: {}, ignored_reasons: [] }],
        settings: {},
      },
    });
    expect(job.generationSnapshot).toMatchObject({ prompt: "free draft, recommended tag", draftPrompt: "free draft", negativePrompt: "actual negative", draftNegativePrompt: "draft negative" });
  });

  it("preserves exact recommendation pin resource ownership separately from the shared ref DTO", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_recommendation_ownership",
      status: "succeeded",
      generation_snapshot: {
        recommendation_preset_refs: [{ preset_id: "pst_ownership_12345678", revision: 2, revision_id: "psr_ownership_12345678", checksum: "a".repeat(64) }],
        recommendation_preset_ref_resources: { "pst_ownership_12345678": ["model:ims_model_12345678", "lora:wad_style_12345678", "unknown:ignored"] },
        settings: {},
      },
    });
    expect(job.generationSnapshot?.recommendationPresetRefResources).toEqual({ "pst_ownership_12345678": ["model:ims_model_12345678", "lora:wad_style_12345678"] });
  });

  it("preserves an explicit empty LoRA selection list in the immutable snapshot", () => {
    expect(normalizeImageGenerationJob({ run_id: "run_empty_lora_snapshot", status: "succeeded", generation_snapshot: { lora_selections: [], lora_1_id: "wad_stale_flattened", lora_1_strength: 1, settings: { lora_1_id: "wad_stale_flattened", lora_1_strength: 1 } } }).generationSnapshot?.loraSelections).toEqual([]);
    expect(normalizeImageGenerationJob({ run_id: "run_unknown_lora_snapshot", status: "succeeded", generation_snapshot: { settings: {} } }).generationSnapshot?.loraSelections).toBeUndefined();
  });

  it("maps persisted OFF recommendation switches even when refs and LoRA selections are empty", () => {
    expect(normalizeImageGenerationJob({ run_id: "run_off_switches", status: "succeeded", generation_snapshot: { recommendation_switches: { model: { settings_enabled: false, prompt_enabled: false }, loras: {} }, lora_selections: [], recommendation_preset_refs: [], settings: {} } }).generationSnapshot?.recommendationSwitches).toEqual({ model: { settingsEnabled: false, promptEnabled: false }, loras: {} });
  });

  it("keeps the uploaded Asset checksum for durable Project reference binding", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ asset_id: "ast_uploaded_reference", checksum: "a".repeat(64), mime_type: "image/png", state: "ready" }, 201));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await expect(client.uploadAssetWithMetadata(new File(["image"], "reference.png", { type: "image/png" }))).resolves.toEqual({ assetId: "ast_uploaded_reference", checksum: "a".repeat(64) });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    expect(String(fetchImpl.mock.calls[0]?.[0])).toContain("/api/v1/assets/upload");
  });

  it("uses the canonical content route when a succeeded output has only an asset id", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_content_only",
      status: "succeeded",
      output_asset_ids: ["ast_content_only"],
      output_asset_urls: [],
      created_at: "2026-08-29T00:00:00Z",
    });

    expect(job.output).toMatchObject({ assetRoute: "/api/v1/assets/ast_content_only/content" });
    expect(job.output).not.toHaveProperty("thumbnailRoute");
    expect(job.output).not.toHaveProperty("posterRoute");
  });

  it("preserves explicit validated thumbnail and poster routes without inferring either route", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_explicit_media",
      status: "succeeded",
      output_asset_ids: ["ast_explicit_media"],
      output_asset_urls: ["/api/v1/assets/ast_explicit_media/content"],
      output_asset_thumbnail_urls: ["/api/v1/assets/ast_explicit_media/thumbnail"],
      output_asset_poster_urls: ["/api/v1/assets/ast_explicit_media/poster"],
      created_at: "2026-08-29T00:00:00Z",
    });

    expect(job.output).toMatchObject({
      assetRoute: "/api/v1/assets/ast_explicit_media/content",
      thumbnailRoute: "/api/v1/assets/ast_explicit_media/thumbnail",
      posterRoute: "/api/v1/assets/ast_explicit_media/poster",
    });
  });

  it("drops foreign and non-canonical optional media routes instead of falling back to inferred paths", () => {
    const job = normalizeImageGenerationJob({
      run_id: "run_invalid_media",
      status: "succeeded",
      output_asset_ids: ["ast_invalid_media"],
      output_asset_urls: ["/api/v1/assets/ast_invalid_media/content"],
      output_asset_thumbnail_urls: ["https://foreign.invalid/api/v1/assets/ast_invalid_media/thumbnail"],
      output_asset_poster_urls: ["/api/v1/assets/ast_invalid_media/poster?size=large"],
      created_at: "2026-08-29T00:00:00Z",
    });

    expect(job.output).toMatchObject({ assetRoute: "/api/v1/assets/ast_invalid_media/content" });
    expect(job.output).not.toHaveProperty("thumbnailRoute");
    expect(job.output).not.toHaveProperty("posterRoute");
  });

  it("keeps fake completed outputs content-only and loadable through the canonical asset route", async () => {
    const client = createFakeImageGenerationApiClient();
    const created = await client.createGeneration({ prompt: "A fake output", inputAssetIds: [], idempotencyKey: "fake-output-0001" });
    await client.getGeneration!(created.id);
    await client.getGeneration!(created.id);
    const completed = await client.getGeneration!(created.id);

    expect(completed).toMatchObject({ status: "succeeded", assetId: expect.stringMatching(/^ast_[A-Za-z0-9_-]+$/) });
    expect(completed.output).toMatchObject({ assetRoute: `/api/v1/assets/${completed.assetId}/content` });
    expect(completed.output).not.toHaveProperty("thumbnailRoute");
    expect(completed.output).not.toHaveProperty("posterRoute");
  });

  it("uses the Scenario facade while keeping model identity opaque", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const story = { title: "A day", summary: "", scenes: [{ ordinal: 1, title: "Start", description: "Start", visual_prompt: "start", negative_prompt: "", speaker: "", dialogue: "(no dialogue)", placement: "bottom" }] };
    const snapshot = { id: "scn_demo", character_id: "char_demo", character: { name: "Aoi" }, situation_id: "sit_demo", scene_count: 1, image_model_selection_id: "ims_demo_model", status: "draft", title: "A day", story, scenes: [{ scene_id: "scene_demo", ordinal: 1, story: story.scenes[0], runs: [] }] };
    const fetchImpl = vi.fn<typeof fetch>(async (url, init) => {
      calls.push({ url: String(url), init });
      if (String(url).endsWith("/situations")) return response([{ id: "sit_demo", title: "A day", summary: "", source: "builtin", story }]);
      if (String(url).endsWith("/scenarios")) return response(snapshot, 201);
      if (String(url).endsWith("/story")) return response(snapshot);
      if (String(url).endsWith("/generate")) return response({ scenario: { ...snapshot, status: "queued" }, runs: [{ scene_ordinal: 1, response: { run_id: "run_scenario_1", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-23T00:00:00Z" } }] }, 202);
      if (String(url).includes("/scenes/1/regenerate")) return response({ scenario: { ...snapshot, status: "queued" }, runs: [{ scene_ordinal: 1, response: { run_id: "run_scenario_2", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-23T00:00:00Z" } }] }, 202);
      return response({});
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await expect(client.listSituations?.()).resolves.toEqual([expect.objectContaining({ id: "sit_demo", title: "A day", source: "builtin" })]);
    const created = await client.createScenarioDraft?.({ character: { name: "Aoi", positive_prompt: "Aoi" }, characterId: "char_demo", situationId: "sit_demo", sceneCount: 1, imageModelSelectionId: "ims_demo_model", reviewBeforeGeneration: true });
    expect(created).toMatchObject({ id: "scn_demo", imageModelSelectionId: "ims_demo_model" });
    const createBody = JSON.parse(String(calls.find((item) => item.url.endsWith("/scenarios"))?.init?.body));
    expect(createBody).toMatchObject({ character_id: "char_demo", situation_id: "sit_demo", image_model_selection_id: "ims_demo_model", review_before_generation: true });
    expect(createBody).not.toHaveProperty("provider_id");
    const generated = await client.generateScenario?.("scn_demo", { story: { title: "A day", summary: "", scenes: [{ ordinal: 1, title: "Start", description: "Start", visualPrompt: "start", negativePrompt: "", speaker: "", dialogue: "(no dialogue)", placement: "bottom" }] }, generationSettings: { cfg: 4, checkpoint: "never-send" }, acceptMeteredGeneration: true });
    expect(generated?.runs[0]).toMatchObject({ sceneOrdinal: 1, job: { id: "run_scenario_1" } });
    const generateBody = JSON.parse(String(calls.find((item) => item.url.endsWith("/generate"))?.init?.body));
    expect(generateBody.generation_settings).toEqual({ cfg: 4 });
    expect(generateBody.accept_metered_generation).toBe(true);
    await client.regenerateScenarioScene?.("scn_demo", 1, { imageModelSelectionId: "ims_other_model" });
    expect(calls.some((item) => item.url.includes("/scenarios/scn_demo/scenes/1/regenerate"))).toBe(true);
  });

  it("maps a flattened catalog and serializes only the opaque selection plus settings", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url, _init) => {
      if (String(url).endsWith("/image-generation/catalog")) return response({
        engines: [{ id: "ien_novelai", label: "NovelAI" }],
        families: [{ id: "ifm_novelai_v5", label: "NovelAI V5 Full" }],
        selections: [
          { image_model_selection_id: "ims_novelai_v5", label: "NovelAI V5 Full", group: "NovelAI", available: true, max_reference_assets: 3, generic_reference_requires_metered_confirmation: true, transport: "api", provider_family: "chatgpt", default_for_provider: false },
          { image_model_selection_id: "ims_sdxl_missing", label: "SDXL / Illustrious — missing", group: "ComfyUI Local / SDXL", available: false, issues: [{ code: "model_missing", message: "Checkpoint missing", action: "Refresh ComfyUI" }] },
        ],
        // The hierarchy projection repeats the same selection but omits the
        // policy fields.  The mapper must not erase the flattened contract.
        models: [{ image_model_selection_id: "ims_novelai_v5", model_id: "model_novelai_v5", label: "NovelAI V5 Full", available: true }],
        available: true,
      });
      return response({ run_id: "run_catalog_selection", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" });
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    const catalog = await client.getImageGenerationCatalog?.();
    expect(catalog?.selections).toEqual(expect.arrayContaining([
      expect.objectContaining({ imageModelSelectionId: "ims_novelai_v5", label: "NovelAI V5 Full", available: true, maxReferenceAssets: 3, genericReferenceRequiresMeteredConfirmation: true, transport: "api", providerFamily: "chatgpt", defaultForProvider: false }),
      expect.objectContaining({ imageModelSelectionId: "ims_sdxl_missing", available: false, issues: [expect.objectContaining({ code: "model_missing" })] }),
    ]));
    expect(catalog?.selections).toHaveLength(2);
    await client.createGeneration({ prompt: "A catalog image", inputAssetIds: [], imageModelSelectionId: "ims_novelai_v5", generationSettings: { steps: 28, cfg: 6.5, provider_id: "should-not-cross-boundary" }, idempotencyKey: "image-catalog-0001" });
    const request = fetchImpl.mock.calls.find(([url]) => String(url).endsWith("/image-generations"));
    const body = JSON.parse(String(request?.[1]?.body));
    expect(body).toEqual({ prompt: "A catalog image", input_asset_ids: [], image_model_selection_id: "ims_novelai_v5", generation_settings: { steps: 28, cfg: 6.5 }, idempotency_key: "image-catalog-0001" });
    expect(body).not.toHaveProperty("engine_id");
    expect(body).not.toHaveProperty("family_id");
    expect(body).not.toHaveProperty("provider_id");
  });

  it("serializes image_save separately from provider generation settings", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_image_save", status: "queued" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({ prompt: "A JPEG room", inputAssetIds: [], generationSettings: { quality: "high" }, imageSave: { format: "jpeg", quality: 72, jpegBackground: "#ffccaa" }, idempotencyKey: "image-save-0001" });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.generation_settings).toEqual({ quality: "high" });
    expect(body.image_save).toEqual({ format: "jpeg", quality: 72, jpeg_background: "#ffccaa" });
  });

  it("serializes the explicit WebP quality in image_save without changing provider quality", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_image_save_webp", status: "queued" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({ prompt: "A compact generated image", inputAssetIds: [], generationSettings: { quality: "high" }, imageSave: { format: "webp", quality: 85, jpegBackground: "#ffffff" }, idempotencyKey: "image-save-webp-0001" });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.generation_settings).toEqual({ quality: "high" });
    expect(body.image_save).toEqual({ format: "webp", quality: 85, jpeg_background: "#ffffff" });
  });

  it("maps browser transport and provider defaults without turning them into API credentials", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url, _init) => {
      if (String(url).endsWith("/image-generation/catalog")) return response({
        selections: [
          { image_model_selection_id: "ims_browser_gemini", label: "Nano Banana Web · Image generation", provider_family: "gemini", transport: "browser", default_for_provider: true, available: false, issues: [{ code: "browser_connection_required", message: "Connect browser" }] },
          { image_model_selection_id: "ims_api_gemini", label: "Gemini API · Gemini 3.1 Flash Image", provider_family: "gemini", transport: "api", default_for_provider: false, available: false, issues: [{ code: "credential_missing", message: "Configure API" }] },
        ],
        provider_defaults: { gemini: "ims_browser_gemini" },
        preferred_provider_family: "gemini",
      });
      return response({});
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    const catalog = await client.getImageGenerationCatalog?.();
    expect(catalog?.providerDefaults).toEqual({ gemini: "ims_browser_gemini" });
    expect(catalog?.preferredProviderFamily).toBe("gemini");
    expect(catalog?.selections[0]).toEqual(expect.objectContaining({
      group: "Gemini",
      transport: "browser",
      providerFamily: "gemini",
      defaultForProvider: true,
    }));
    expect(catalog?.selections[1]).toEqual(expect.objectContaining({ transport: "api", defaultForProvider: false }));
  });

  it("keeps Project ownership separate while carrying preset and Prompt Library identities", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_url, _init) => response({ run_id: "run_creation_pin", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({
      prompt: "A pinned image",
      inputAssetIds: [],
      presetIds: ["pst_demo_00000001"],
      promptFragments: [{ componentId: "cmp_demo_00000001", componentRevisionId: "cmpr_demo_00000001", label: "Light", namespacePath: "lighting" }],
      creationArtifactPin: { artifactId: "pdr_demo_00000001", revisionId: "prv_demo_00000001", revisionChecksum: "a".repeat(64) },
      idempotencyKey: "image-creation-pin-1",
    });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.creation_artifact_pin).toEqual({ artifact_id: "pdr_demo_00000001", revision_id: "prv_demo_00000001", revision_checksum: "a".repeat(64) });
    expect(body.preset_ids).toEqual(["pst_demo_00000001"]);
    expect(body.prompt_fragments).toEqual([{ component_id: "cmp_demo_00000001", component_revision_id: "cmpr_demo_00000001", label: "Light", namespace_path: "lighting" }]);
    expect(body).not.toHaveProperty("assistant_artifact_id");
  });

  it("serializes only prompt, refs, optional aspect ratio, and idempotency", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url, _init) => {
      if (String(url).endsWith("/image-generation/capabilities")) return response({ enabled: true, available: true, max_input_assets: 3, supported_aspect_ratios: ["1:1"] });
      return response({ run_id: "run_image_contract", image_generation_id: "imggen_contract", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" });
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.getCapabilities();
    await client.createGeneration({ prompt: "A quiet room", inputAssetIds: ["ast_reference_a", "ast_reference_b", "ast_reference_c"], aspectRatio: "1:1", idempotencyKey: "image-contract-0001" });
    const request = fetchImpl.mock.calls.find(([url]) => String(url).endsWith("/image-generations"));
    expect(request).toBeDefined();
    const body = JSON.parse(String(request?.[1]?.body));
    expect(body).toEqual({ prompt: "A quiet room", input_asset_ids: ["ast_reference_a", "ast_reference_b", "ast_reference_c"], aspect_ratio: "1:1", idempotency_key: "image-contract-0001" });
    expect(Object.keys(body).sort()).toEqual(["aspect_ratio", "idempotency_key", "input_asset_ids", "prompt"]);
    expect(body).not.toHaveProperty("provider_id");
    expect(body).not.toHaveProperty("model_id");
    expect(body).not.toHaveProperty("executor");
  });

  it("serializes the structured semantic envelope without provider identity or paths", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_image_semantics", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({
      prompt: "two friends in a cafe",
      inputAssetIds: [],
      imageModelSelectionId: "ims_novelai_v5_full",
      generationSettings: { steps: 28, cfg: 6.5, provider_id: "must-not-cross-boundary" },
      imageSemantics: {
        characters: [{ prompt: "girl, red hair", negativePrompt: "blue hair", position: { x: 0.2, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } }],
        preserveCharacterOrder: true,
        vibes: [],
      },
      idempotencyKey: "image-semantic-contract-0001",
    });
    const request = fetchImpl.mock.calls.find(([url]) => String(url).endsWith("/image-generations"));
    const body = JSON.parse(String(request?.[1]?.body));
    expect(body.image_semantics).toEqual({
      characters: [{ prompt: "girl, red hair", negative_prompt: "blue hair", position: { x: 0.2, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } }],
      preserve_character_order: true,
      image_to_image: null,
      inpaint: null,
      vibes: [],
    });
    expect(body).toMatchObject({ prompt: "two friends in a cafe", image_model_selection_id: "ims_novelai_v5_full", generation_settings: { steps: 28, cfg: 6.5 } });
    expect(body).not.toHaveProperty("provider_id");
    expect(JSON.stringify(body)).not.toMatch(/provider|executor|workflow|path/i);
  });

  it("serializes recommendation pin checksums on the normal image request", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_recommendation_pin", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({
      prompt: "recommendation pin",
      inputAssetIds: [],
      recommendationPresetRefs: [{ presetId: "pst_recommendation_1", presetRevision: 3, presetRevisionId: "psr_recommendation_1", presetChecksum: "a".repeat(64) }],
      recommendationSwitches: { model: { settingsEnabled: true, promptEnabled: false }, loras: {} },
      idempotencyKey: "recommendation-pin-normal",
    });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.recommendation_preset_refs).toEqual([{ preset_id: "pst_recommendation_1", preset_revision: 3, preset_revision_id: "psr_recommendation_1", checksum: "a".repeat(64) }]);
  });

  it("maps capability availability and server-owned aspect options", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ server_time: "2026-08-10T00:00:00Z", capabilities: [{ capability_id: "imgcap_ready", label: "Ready image", enabled: true, configured: true, verification: "verified", aspect_ratios: [{ value: "4:3", label: "Landscape" }] }], max_input_assets: 3 }));
    const capabilities = await createHttpImageGenerationApiClient({ fetchImpl }).getCapabilities();
    expect(capabilities).toMatchObject({ enabled: true, available: true, maxInputAssets: 3, aspectRatios: [{ value: "4:3", label: "Landscape" }] });
    expect(capabilities.capabilities[0]).toMatchObject({ capabilityId: "imgcap_ready", verification: "verified" });
  });

  it("preserves configured and unconfigured readiness values", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ capabilities: [
      { capability_id: "imgcap_configured", label: "Configured image", enabled: true, configured: true, verification: "configured", aspect_ratios: [] },
      { capability_id: "imgcap_unconfigured", label: "Unavailable image", enabled: false, configured: false, verification: "unconfigured", aspect_ratios: [] },
    ], server_time: "2026-08-10T00:00:00Z" }));
    const capabilities = await createHttpImageGenerationApiClient({ fetchImpl }).getCapabilities();
    expect(capabilities.capabilities).toEqual(expect.arrayContaining([
      expect.objectContaining({ capabilityId: "imgcap_configured", verification: "configured" }),
      expect.objectContaining({ capabilityId: "imgcap_unconfigured", verification: "unconfigured" }),
    ]));
  });

  it("rejects a fourth reference before making a request", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({}));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await expect(client.createGeneration({ prompt: "Too many", inputAssetIds: ["a", "b", "c", "d"], idempotencyKey: "image-contract-0002" })).rejects.toMatchObject({ status: 422 });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("allows a four-item raw union when structured source/mask inputs leave generic references within their separate limit", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ run_id: "run_image_union4", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({
      prompt: "Source plus mask and references",
      inputAssetIds: ["ast_source_aaaaaaaa", "ast_mask_aaaaaaaa", "ast_reference_aaaaaaaa", "ast_reference_bbbbbbbb"],
      attachmentRoles: {
        ast_source_aaaaaaaa: "image-to-image",
        ast_mask_aaaaaaaa: "mask",
        ast_reference_aaaaaaaa: "reference",
        ast_reference_bbbbbbbb: "reference",
      },
      imageSemantics: {
        characters: [],
        preserveCharacterOrder: true,
        inpaint: { assetId: "ast_source_aaaaaaaa", maskAssetId: "ast_mask_aaaaaaaa", addOriginalImage: false, strength: 0.42 },
        vibes: [],
      },
      idempotencyKey: "image-contract-union4",
    });
    const request = fetchImpl.mock.calls.find(([url]) => String(url).endsWith("/image-generations"));
    const body = JSON.parse(String(request?.[1]?.body));
    expect(body.image_semantics.inpaint.strength).toBe(0.42);
    expect(body.input_asset_ids).toHaveLength(4);
    expect(body.attachment_roles).toEqual(expect.objectContaining({ ast_mask_aaaaaaaa: "mask" }));
  });

  it("rejects prompts longer than the server contract limit before making a request", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({}));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await expect(client.createGeneration({ prompt: "x".repeat(IMAGE_GENERATION_PROMPT_MAX_LENGTH + 1), inputAssetIds: [], idempotencyKey: "image-contract-0003" })).rejects.toMatchObject({ status: 422 });
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  it("serializes only semantic size and metered consent fields", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_url, _init) => response({ run_id: "run_image_size", status: "queued", output_kind: "image", output_asset_ids: [], output_asset_urls: [], created_at: "2026-08-10T00:00:00Z" }));
    const client = createHttpImageGenerationApiClient({ fetchImpl });
    await client.createGeneration({ prompt: "A custom room", inputAssetIds: [], sizePresetId: "custom", width: 1216, height: 832, acceptMeteredGeneration: true, idempotencyKey: "image-size-contract-01" });
    const request = fetchImpl.mock.calls[0];
    const body = JSON.parse(String(request?.[1]?.body));
    expect(body).toEqual({ prompt: "A custom room", input_asset_ids: [], idempotency_key: "image-size-contract-01", size_preset_id: "custom", width: 1216, height: 832, accept_metered_generation: true });
    expect(body).not.toHaveProperty("provider_id");
    expect(body).not.toHaveProperty("model_id");
    expect(body).not.toHaveProperty("executor_kind");
  });

  it("maps Body Repair plans and child Runs through the authenticated semantic surface", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    const plan = {
      plan_id: "brp_body_repair_1",
      status: "ready",
      revision: 3,
      source_output_version_id: "outv_source_1",
      source_output_id: "out_source_1",
      source_asset_id: "ast_source_1",
      source_checksum: "a".repeat(64),
      source_content_url: "/api/v1/assets/ast_source_1/content",
      source_width: 640,
      source_height: 832,
      persons: [{ person_index: 0, mask_asset_id: "ast_person_1", mask_checksum: "b".repeat(64), mask_content_url: "/api/v1/assets/ast_person_1/content", bbox_xyxy: [10, 10, 400, 800], area_ratio: 0.24 }],
      selected_person_index: 0,
      auto_mask_asset_id: "ast_auto_mask_1",
      auto_mask_content_url: "/api/v1/assets/ast_auto_mask_1/content",
      warnings: [],
    };
    const fetchImpl = vi.fn<typeof fetch>(async (url, init) => {
      calls.push({ url: String(url), init });
      if (String(url).endsWith("/body-repairs/capability")) return response({ enabled: true, sam31_ready: true, sam3d_ready: true, anima_inpaint_ready: true, structure_guide_ready: false, sam3d_model_id: "sam_3d_body_dinov3_int8_convrot.safetensors", issues: [] });
      if (String(url).endsWith("/body-repairs") && init?.method === "POST") return response(plan, 202);
      if (String(url).endsWith("/body-repairs/brp_body_repair_1/generate")) return response({ plan: { ...plan, status: "generating", revision: 4, repair_run_id: "run_body_repair_1" }, job: { run_id: "run_body_repair_1", status: "queued", progress: 0, purpose: "body_repair", output_kind: "image", output_version_id: "outv_repaired_1", output_asset_id: "ast_repaired_1", output_asset_urls: ["/api/v1/assets/ast_repaired_1/content"], created_at: "2026-08-29T00:00:00Z" } }, 202);
      return response(plan);
    });
    const client = createHttpImageGenerationApiClient({ fetchImpl, getToken: () => "memory-only-token" });
    await expect(client.getBodyRepairCapability?.()).resolves.toMatchObject({ enabled: true, sam3dReady: true });
    const created = await client.createBodyRepair?.("outv_source_1", "body-repair-idempotency-1");
    expect(created).toMatchObject({ planId: "brp_body_repair_1", sourceContentUrl: "/api/v1/assets/ast_source_1/content", persons: [expect.objectContaining({ maskContentUrl: "/api/v1/assets/ast_person_1/content" })] });
    const result = await client.generateBodyRepair?.("brp_body_repair_1", 3, { prompt: "restore the missing arm", negativePrompt: "extra limbs", denoise: 0.65, repairStrength: 1, featherPx: 16, structureGuideEnabled: false, structureStrength: 0.55 });
    expect(result?.job).toMatchObject({ id: "run_body_repair_1", purpose: "body_repair", outputKind: "image", outputVersionId: "outv_repaired_1", assetId: "ast_repaired_1" });
    const generateCall = calls.find((item) => item.url.endsWith("/body-repairs/brp_body_repair_1/generate"));
    expect(JSON.parse(String(generateCall?.init?.body))).toEqual({ expected_revision: 3, settings: { prompt: "restore the missing arm", negative_prompt: "extra limbs", denoise: 0.65, repair_strength: 1, feather_px: 16, structure_guide_enabled: false, structure_strength: 0.55 } });
    expect(new Headers(generateCall?.init?.headers).get("Authorization")).toBe("Bearer memory-only-token");
  });
});


it("preserves the local Qwen catalog contract with ten references and RGBA", async () => {
  const fetchImpl = vi.fn<typeof fetch>(async () => response({ selections: [{ image_model_selection_id: "ims_qwen21_catalog", label: "Qwen-Image-2.1", executor_kind: "remote_image", transport: "local", provider_family: "qwen", available: true, issues: [], max_input_assets: 10, max_reference_assets: 10, controls: [{ id: "alpha_output", label: "背景を透過", type: "boolean", default: false }], defaults: { alpha_output: false }, structured_capabilities: { alpha_output: true } }] }));
  const client = createHttpImageGenerationApiClient({ fetchImpl });
  const catalog = await client.getImageGenerationCatalog!();
  expect(catalog.selections[0]).toMatchObject({ available: true, transport: "local", providerFamily: "qwen", maxReferenceAssets: 10, maxInputAssets: 10, structuredCapabilities: { alphaOutput: true } });
});

it("projects fixed_recipe / fixedRecipe onto catalog selections without inventing it", async () => {
  const fixedRecipe = {
    recipe_id: "anyangle_camera_transfer",
    prompt: "Change the camera angle from <image2> to <image1>.",
    prompt_editable: false,
    input_slots: [
      { role: "camera_guide", label: "Camera guide", description: "目的のカメラ角度 / Blender / Tripo / Gaussian Splat / 3D render", image_number: 1, required: true, min_items: 1, max_items: 1 },
      { role: "source_image", label: "Original image", description: "キャラクター・衣装・画風・背景を維持する元画像", image_number: 2, required: true, min_items: 1, max_items: 1 },
    ],
    fixed_parameters: { lora_strength: 1, scale: 3 },
    notices: ["Local / no external API"],
  };
  const fetchImpl = vi.fn<typeof fetch>(async () => response({
    selections: [
      { image_model_selection_id: "ims_anyangle", label: "Custom Label", available: true, issues: [], controls: [], defaults: {}, fixed_recipe: fixedRecipe },
      { image_model_selection_id: "ims_plain", label: "Plain", available: true, issues: [], controls: [], defaults: {} },
      { image_model_selection_id: "ims_null_recipe", label: "Null recipe", available: true, issues: [], controls: [], defaults: {}, fixedRecipe: null },
    ],
  }));
  const client = createHttpImageGenerationApiClient({ fetchImpl });
  const catalog = await client.getImageGenerationCatalog!();
  expect(catalog.selections[0].fixedRecipe).toMatchObject({
    recipeId: "anyangle_camera_transfer",
    prompt: "Change the camera angle from <image2> to <image1>.",
    promptEditable: false,
    inputSlots: [
      expect.objectContaining({ role: "camera_guide", label: "Camera guide", imageNumber: 1 }),
      expect.objectContaining({ role: "source_image", label: "Original image", imageNumber: 2 }),
    ],
    fixedParameters: { loraStrength: 1, scale: 3 },
    notices: ["Local / no external API"],
  });
  expect(catalog.selections[1].fixedRecipe).toBeUndefined();
  expect(catalog.selections[2].fixedRecipe).toBeNull();
});


it("LoRA previewは認証transportとopaque IDを使い、外部URLを採用しない", async () => {
  const fetchImpl = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => String(input).endsWith("/preview") ? new Response(new Blob(["image"], { type: "image/webp" })) : response({ items: [{ adapter_id: "wad_preview123", label: "style/ink.safetensors", display_name: "Ink", category: "style", preview_url: "https://untrusted.example/image.png" }] }));
  const client = createHttpImageGenerationApiClient({ fetchImpl, getToken: () => "unit-test-token" });
  expect(await client.listLoras!()).toEqual([{ adapterId: "wad_preview123", label: "style/ink.safetensors", displayName: "Ink", category: "style", previewUrl: undefined }]);
  await client.loadLoraPreview!("wad_preview123");
  expect(String(fetchImpl.mock.calls[1][0])).toBe("/api/v1/image-generation/loras/wad_preview123/preview");
  expect(new Headers(fetchImpl.mock.calls[1][1]?.headers).get("Authorization")).toBe("Bearer unit-test-token");
  await expect(client.loadLoraPreview!("../private")).rejects.toThrow();
  expect(fetchImpl).toHaveBeenCalledTimes(2);
});

it("keeps Anima model-specific defaults and unavailable reasons without exposing runtime paths", async () => {
  const selections = [
    { image_model_selection_id: "ims_cat_tower", label: "Anima Cat Tower v0.1", steps: 30, sampler: "er_sde", width: 1536, available: true },
    { image_model_selection_id: "ims_lavender_bf16", label: "Lavender BF16", steps: 25, sampler: "euler", width: 1280, available: true },
    { image_model_selection_id: "ims_lavender_mxfp8", label: "Lavender MXFP8", steps: 25, sampler: "euler", width: 1280, available: false },
    { image_model_selection_id: "ims_nya_candidate", label: "Nya compatibility candidate / app defaults", steps: 30, sampler: "er_sde", width: 1536, available: true },
    { image_model_selection_id: "ims_cat_tower_plus", label: "Cat Tower Plus BF16 / base-derived app defaults", steps: 30, sampler: "euler", width: 1152, available: true },
    { image_model_selection_id: "ims_cat_tower_plus_int8", label: "Cat Tower Plus INT8 / compatibility candidate", steps: 30, sampler: "euler", width: 1152, available: false },
  ];
  const fetchImpl = vi.fn<typeof fetch>(async (url) => {
    if (String(url).endsWith("/image-generation/catalog")) return response({
      selections: selections.map(({ steps, sampler, width, ...item }) => ({
        ...item, executor_kind: "comfy", max_input_assets: 0,
        controls: [{ control_id: "steps", label: "Steps", control_type: "integer", default: steps }],
        defaults: { steps, sampler_name: sampler, width, height: width === 1152 ? 1536 : 1280, scheduler: width === 1152 ? "sgm_uniform" : "simple", negative_prompt: "" },
        issues: item.available ? [] : [{ code: "model_missing", message: "This precision is missing" }],
        provider_model_id: "private/runtime/name.safetensors",
      })),
    });
    return response({ run_id: "run_lavender", status: "queued", output_kind: "image" });
  });
  const client = createHttpImageGenerationApiClient({ fetchImpl });
  const catalog = await client.getImageGenerationCatalog!();
  expect(catalog.selections).toHaveLength(6);
  expect(catalog.selections.map((item) => item.defaults.steps)).toEqual([30, 25, 25, 30, 30, 30]);
  expect(catalog.selections.map((item) => item.defaults.sampler_name)).toEqual(["er_sde", "euler", "euler", "er_sde", "euler", "euler"]);
  expect(catalog.selections[4].defaults).toMatchObject({ width: 1152, height: 1536, scheduler: "sgm_uniform" });
  expect(catalog.selections[5].available).toBe(false);
  expect(catalog.selections[2].issues[0].code).toBe("model_missing");
  expect(catalog.selections[3].available).toBe(true);
  expect(JSON.stringify(catalog)).not.toContain("private/runtime");
  await client.createGeneration({ prompt: "A quiet garden", inputAssetIds: [], imageModelSelectionId: "ims_lavender_bf16", generationSettings: catalog.selections[1].defaults, idempotencyKey: "lavender-profile-client" });
  const sent = JSON.parse(String(fetchImpl.mock.calls.at(-1)?.[1]?.body));
  expect(sent.image_model_selection_id).toBe("ims_lavender_bf16");
  expect(sent.generation_settings).toMatchObject({ steps: 25, sampler_name: "euler" });
  expect(JSON.stringify(sent)).not.toContain("safetensors");
});
