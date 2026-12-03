import { describe, expect, it, vi } from "vitest";
import { createFakeVariationProgramApiClient, createHttpVariationProgramApiClient } from "./variationProgramClient";
import { RETIRED_ANIMA_INPAINT_REFERENCE_ID, RETIRED_IMAGE_REFERENCE_REASON } from "./imageReferenceSettings";

describe("variationProgramClient", () => {
  it("動画部品の選択を認証済み通信で送る", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ prompt: {}, provenance: {}, h3_composer: null })));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    await client.promptFromVideoComponents!({ selections: { camera: ["rev1"] }, provider: "wan", workflow: "workflow", family: "wan" });
    expect(fetchImpl).toHaveBeenCalledWith(expect.stringContaining("/api/v1/video/prompt-from-components"), expect.objectContaining({ method: "POST", body: JSON.stringify({ selections: { camera: ["rev1"] }, provider: "wan", workflow: "workflow", family: "wan" }) }));
  });
  it("loads the metadata-only component catalog", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify([{ component_id: "vpc_12345678", latest_revision_id: "vpcr_12345678", namespace_path: "background/test", component_kind: "selectable", role_id: "background", status: "active", label: "Synthetic background" }]), { status: 200, headers: { "Content-Type": "application/json" } }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const catalog = await client.listComponentCatalog!();
    expect(fetchImpl).toHaveBeenCalledWith(expect.stringContaining("/api/v1/variation-components/catalog"), expect.anything());
    expect(catalog[0]).toMatchObject({ componentId: "vpc_12345678", latestRevisionId: "vpcr_12345678", latestRevision: { label: "Synthetic background", templateSource: "" } });
  });
  it("旧参照IDでの新規previewを通信前に拒否する", async () => {
    const fetchImpl = vi.fn<typeof fetch>();
    const settings = Object.freeze({ reference_patch_id: RETIRED_ANIMA_INPAINT_REFERENCE_ID });
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    await expect(client.createPreview({ imageRequest: { prompt: "base", inputAssetIds: [], generationSettings: settings }, programRevisionId: "vpgr_1", promptSchemaRevisionId: "vpsr_1", sampleCount: 1, stageOverrides: [], idempotencyKey: "legacy" })).rejects.toMatchObject({ status: 422, code: "invalid_request", message: RETIRED_IMAGE_REFERENCE_REASON });
    expect(fetchImpl).not.toHaveBeenCalled();
    expect(settings.reference_patch_id).toBe("anima_lllite_inpaint_v2");
  });

  it.each(["anima_kawai_inpaint_lllite", "anima_lllite_v1"])("previewは現行参照設定を保持しsnake/camelの予約claimを除去する: %s", async (reference_patch_id) => {
    const settings = Object.freeze({ reference_patch_id, reference_strength: 0.8, steps: 20, reference_patch_identity: "forged", referencePatchIdentity: "forged", reference_patch_sha256: "a".repeat(64), referencePatchSha256: "b".repeat(64), reference_patch_revision: "a".repeat(40), referencePatchRevision: "b".repeat(40), referencePatchIdentityClaim: "forged" });
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ preview_id: "vpre_current", schema_version: "2.0", combinations: [] }), { status: 200 }));
    await createHttpVariationProgramApiClient({ fetchImpl }).createPreview({ imageRequest: { prompt: "base", inputAssetIds: [], generationSettings: settings }, programRevisionId: "vpgr_1", promptSchemaRevisionId: "vpsr_1", sampleCount: 1, stageOverrides: [], idempotencyKey: "current" });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.image_request.generation_settings).toEqual({ reference_patch_id, reference_strength: 0.8, steps: 20 });
    expect(settings.referencePatchIdentityClaim).toBe("forged");
  });

  it("normal/direct/variation preview keeps immutable recommendation pins and independent switches", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (_url, init) => {
      const body = JSON.parse(String(init?.body));
      expect(body.image_request.recommendation_preset_refs).toEqual([{ preset_id: "pst_recommendation_1", preset_revision: 3, preset_revision_id: "psr_recommendation_1", checksum: "a".repeat(64) }]);
      expect(body.image_request.recommendation_switches).toEqual({ model: { settings_enabled: true, prompt_enabled: false }, loras: { wad_live123456: { settings_enabled: false, prompt_enabled: true } } });
      return new Response(JSON.stringify({ preview_id: "vpre_recommendation", schema_version: "2.0", combinations: [] }), { status: 200 });
    });
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    await client.createPreview({
      imageRequest: {
        prompt: "base",
        inputAssetIds: [],
        recommendationPresetRefs: [{ presetId: "pst_recommendation_1", presetRevision: 3, presetRevisionId: "psr_recommendation_1", presetChecksum: "a".repeat(64) }],
        recommendationSwitches: { model: { settingsEnabled: true, promptEnabled: false }, loras: { wad_live123456: { settingsEnabled: false, promptEnabled: true } } },
      },
      programRevisionId: "vpgr_1",
      promptSchemaRevisionId: "vpsr_1",
      sampleCount: 1,
      stageOverrides: [],
      idempotencyKey: "recommendation-variation-1",
    });
  });

  it("uses the canonical atomic bulk component endpoint", async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      expect(String(url)).toContain("/api/v1/variation-components/bulk");
      const body = JSON.parse(String(init?.body));
      expect(body.idempotency_key).toBe("bulk-components-1");
      expect(body.components).toHaveLength(2);
      expect(body.components[0]).toMatchObject({ component_kind: "selectable", role_id: "character", namespace_path: "characters/bulk/alpha" });
      expect(body.components[0]).not.toHaveProperty("idempotency_key");
      return new Response(JSON.stringify([
        { component_id: "vpc_alpha", component_kind: "selectable", role_id: "character", namespace_path: "characters/bulk/alpha", status: "active", latest_revision_id: "vpcr_alpha" },
        { component_id: "vpc_beta", component_kind: "selectable", role_id: "character", namespace_path: "characters/bulk/beta", status: "active", latest_revision_id: "vpcr_beta" },
      ]), { status: 201, headers: { "content-type": "application/json" } });
    });
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const result = await client.bulkCreateComponents({
      components: [
        { componentKind: "selectable", roleId: "character", namespacePath: "characters/bulk/alpha", label: "Alpha", templateSource: "alpha" },
        { componentKind: "selectable", roleId: "character", namespacePath: "characters/bulk/beta", label: "Beta", templateSource: "beta" },
      ],
      idempotencyKey: "bulk-components-1",
    });
    expect(result.map((item) => item.componentId)).toEqual(["vpc_alpha", "vpc_beta"]);
  });

  it("maps the public snake_case V2 preview projection and keeps provider fields out of the browser model", async () => {
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      expect(init?.body).toContain("program_revision_id");
      expect(init?.body).not.toContain("workflow");
      return new Response(JSON.stringify({ schema_version: "2.0", preview_id: "vpre_1", program: { id: "vpg_1", revision_id: "vpgr_1", label: "Scene", checksum: "p" }, prompt_schema: { id: "vps_1", revision_id: "vpsr_1", label: "Schema", checksum: "s" }, master_seed: 12, sample_count: 1, image_request: { prompt: "base", input_asset_ids: [] }, stage_overrides: [{ stage_id: "character", slot_index: 0, mode: "random" }], combinations: [{ combination_id: "vcom_1", ordinal: 0, party_size: 1, members: [{ stage_id: "character", role_id: "character", slot_index: 0, component_id: "vpc_1", component_revision_id: "vpcr_1", namespace_path: "characters/original/alpha", label: "Alpha", mode: "random", score: {} }], common_prompt: "base", slot_prompts: ["alpha"], positive_prompt: "base, alpha", negative_prompt: "", sample_seed: 99, variable_traces: [], reference_traces: [], choice_traces: [], rule_traces: [], visibility_traces: [], rejection_summary: {}, score: {} }], created_at: "2026-01-01T00:00:00Z" }), { status: 200, headers: { "content-type": "application/json" } });
    });
    const client = createHttpVariationProgramApiClient({ fetchImpl, getToken: () => "token" });
    const result = await client.createPreview({ imageRequest: { prompt: "base", inputAssetIds: [], generationSettings: { workflow: "private", steps: 20 } }, programRevisionId: "vpgr_1", promptSchemaRevisionId: "vpsr_1", sampleCount: 1, stageOverrides: [{ stageId: "character", slotIndex: 0, mode: "random" }], idempotencyKey: "idem" });
    expect(result.schemaVersion).toBe("2.0");
    expect(result.combinations[0].members[0].namespacePath).toBe("characters/original/alpha");
    expect(result.combinations[0].sampleSeed).toBe(99);
    expect(fetchImpl).toHaveBeenCalledWith(expect.stringContaining("/api/v1/variation-program-previews"), expect.objectContaining({ headers: expect.any(Headers) }));
  });

  it("maps structured prompt provenance and calls the server-owned multi-frame projection", async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).includes("/project-sequence")) {
        const body = JSON.parse(String(init?.body));
        expect(body).toEqual({ combination_id: "vcom_structured", title: "Walk cycle", operation_idempotency_key: "project-1" });
        return new Response(JSON.stringify({ sequence_id: "seq_variation_1", frame_count: 3, title: "Walk cycle", replayed: false, sequence: { id: "seq_variation_1", items: [{ item_id: "sqi_1" }] }, provenance: { combination_id: "vcom_structured" } }), { status: 200, headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify({
        schema_version: "2.0",
        preview_id: "vpre_structured",
        program: { id: "vpg_1", revision_id: "vpgr_1", label: "Scene", checksum: "program-checksum" },
        prompt_schema: { id: "vps_1", revision_id: "vpsr_1", label: "Schema", checksum: "schema-checksum" },
        master_seed: 17,
        sample_count: 1,
        image_request: { prompt: "base", input_asset_ids: [] },
        stage_overrides: [],
        combinations: [{
          combination_id: "vcom_structured",
          compiled_plan_json: { common_execution: { prompt_profile_rules_enabled: true, prompt_profile_id: "novelai", prompt_profile_version: "1" } },
          ordinal: 0,
          party_size: 2,
          pose_frame_index: 1,
          pose_frame_count: 3,
          flat_positive_prompt: "base, alpha, beta",
          flat_negative_prompt: "blur",
          common_prompt: "base",
          common_negative_prompt: "blur",
          slot_prompts: ["alpha", "beta"],
          slot_negative_prompts: ["red hair", "low quality"],
          structured: {
            renderer_target: "novelai",
            renderer_version: "typed-prompt-v1",
            common: { scope: "common", positive_atoms: [{ atom_key: "base", text: "base", category: "common", weight: 1, channel: "positive", component_revision_id: "vpcr_base", labels: [] }], negative_atoms: [{ atom_key: "blur", text: "blur", category: "negative", weight: 1, channel: "negative", labels: [] }] },
            slots: [
              { scope: "slot", slot_index: 1, positive_atoms: [{ atom_key: "beta", text: "beta", category: "character", weight: 1.1, channel: "positive", component_revision_id: "vpcr_beta", labels: ["slot:1"] }], negative_atoms: [{ atom_key: "beta-negative", text: "low quality", category: "negative", weight: 1, channel: "negative", labels: [] }], placement: { center: { x: 0.75, y: 0.5 } } },
              { scope: "slot", slot_index: 0, positive_atoms: [{ atom_key: "alpha", text: "alpha", category: "character", weight: 1, channel: "positive", component_revision_id: "vpcr_alpha", labels: ["slot:0"] }], negative_atoms: [{ atom_key: "alpha-negative", text: "red hair", category: "negative", weight: 1, channel: "negative", labels: [] }], placement: { center: { x: 0.25, y: 0.5 } } },
            ],
          },
          execution: { strategy: "native-character-prompts", capability_status: "ready", capability_id: "cap_novelai_character_scene", issues: [] },
          fired_rules: [{ rule_id: "rule_visibility", scope: "slot", slot_index: 1, action: "suppress", reason: "out of frame", priority: 10, atom_keys: ["beta-arm"], condition_labels: ["cropped"] }],
          backtracking_traces: [{ stage_id: "character", slot_index: 1, attempt: 2, component_revision_id: "vpcr_beta", reason: "candidate rejected", locked: false }],
          combination_checksum: "combination-checksum",
          compiled_plan_checksum: "plan-checksum",
          members: [{ stage_id: "character", role_id: "character", slot_index: 0, component_id: "vpc_alpha", component_revision_id: "vpcr_alpha", component_checksum: "component-alpha-checksum", namespace_path: "characters/alpha", label: "Alpha", mode: "fixed", score: {} }],
          positive_prompt: "base, alpha, beta",
          negative_prompt: "blur",
          sample_seed: 123,
          variable_traces: [],
          reference_traces: [],
          choice_traces: [],
          rule_traces: [],
          visibility_traces: [],
          rejection_summary: { rejected: 1 },
          sequence_projection: { available: true, issues: [] },
          score: {},
        }],
        created_at: "2026-01-01T00:00:00Z",
      }), { status: 200, headers: { "content-type": "application/json" } });
    });
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const preview = await client.createPreview({ imageRequest: { prompt: "base", inputAssetIds: [] }, programRevisionId: "vpgr_1", promptSchemaRevisionId: "vpsr_1", sampleCount: 1, stageOverrides: [], idempotencyKey: "preview-1" });
    const combination = preview.combinations[0];
    expect(combination.members[0].componentChecksum).toBe("component-alpha-checksum");
    expect(combination).toMatchObject({ promptProfileId: "novelai", promptProfileVersion: "1" });
    expect(combination.poseFrameCount).toBe(3);
    expect(combination.structured?.rendererTarget).toBe("novelai");
    expect(combination.structured?.slots.map((slot) => slot.slotIndex)).toEqual([0, 1]);
    expect(combination.structured?.slots[0].negativeAtoms[0].text).toBe("red hair");
    expect(combination.structured?.slots[1].placement?.x).toBe(0.75);
    expect(combination.execution).toMatchObject({ strategy: "native-character-prompts", capabilityStatus: "ready" });
    expect(combination.firedRules?.[0]).toMatchObject({ ruleId: "rule_visibility", slotIndex: 1, action: "suppress" });
    expect(combination.backtrackingTraces?.[0]).toMatchObject({ stageId: "character", attempt: 2 });
    expect(combination.flatPositivePrompt).toBe("base, alpha, beta");
    expect(combination.combinationChecksum).toBe("combination-checksum");
    const projected = await client.projectSequence!("vpre_structured", { combinationId: "vcom_structured", title: "Walk cycle", operationIdempotencyKey: "project-1" });
    expect(projected).toMatchObject({ sequenceId: "seq_variation_1", frameCount: 3, title: "Walk cycle", replayed: false });
    expect(fetchImpl).toHaveBeenCalledWith(expect.stringContaining("/project-sequence"), expect.objectContaining({ method: "POST" }));
  });

  it("maps only canonical member checksum spellings", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      schema_version: "2.0",
      preview_id: "vpre_member_checksums",
      program: { id: "vpg_1", revision_id: "vpgr_1", label: "Scene", checksum: "p" },
      prompt_schema: { id: "vps_1", revision_id: "vpsr_1", label: "Schema", checksum: "s" },
      master_seed: 1,
      sample_count: 1,
      image_request: { prompt: "base", input_asset_ids: [] },
      stage_overrides: [],
      combinations: [{
        combination_id: "vcom_member_checksums",
        ordinal: 0,
        party_size: 1,
        members: [
          { stage_id: "character", role_id: "character", component_id: "vpc_snake", component_revision_id: "vpcr_snake", component_checksum: "snake-checksum", namespace_path: "characters/snake", label: "Snake", mode: "random", score: {} },
          { stage_id: "character", role_id: "character", component_id: "vpc_camel", component_revision_id: "vpcr_camel", componentChecksum: "camel-checksum", namespace_path: "characters/camel", label: "Camel", mode: "random", score: {} },
          { stage_id: "character", role_id: "character", component_id: "vpc_legacy", component_revision_id: "vpcr_legacy", checksum: "legacy-checksum", namespace_path: "characters/legacy", label: "Legacy", mode: "random", score: {} },
        ],
        common_prompt: "base",
        slot_prompts: [],
        positive_prompt: "base",
        negative_prompt: "",
        sample_seed: 1,
        variable_traces: [],
        reference_traces: [],
        choice_traces: [],
        rule_traces: [],
        visibility_traces: [],
        rejection_summary: {},
        score: {},
      }],
      created_at: "2026-01-01T00:00:00Z",
    }), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const preview = await client.createPreview({ imageRequest: { prompt: "base", inputAssetIds: [] }, programRevisionId: "vpgr_1", promptSchemaRevisionId: "vpsr_1", sampleCount: 1, stageOverrides: [], idempotencyKey: "member-checksums" });
    expect(preview.combinations[0].members.map((member) => member.componentChecksum)).toEqual(["snake-checksum", "camel-checksum", undefined]);
  });

  it("strips scope headers and maps an error envelope", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: { code: "variation_program_invalid", message: "Invalid Program" } }), { status: 422 }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    await expect(client.listPrograms()).rejects.toMatchObject({ status: 422, code: "variation_program_invalid", message: "Invalid Program" });
    const [, init] = (fetchImpl.mock.calls as unknown as [RequestInfo | URL, RequestInit?][])[0];
    expect((init?.headers as Headers).get("x-role")).toBeNull();
  });

  it("supports pose-first fake previews, trace fields, and combination-only submit", async () => {
    const client = createFakeVariationProgramApiClient();
    const [program] = await client.listPrograms();
    const [schema] = await client.listPromptSchemas();
    const preview = await client.createPreview({ imageRequest: { prompt: "clean room", inputAssetIds: [] }, programRevisionId: program.latestRevisionId, promptSchemaRevisionId: schema.latestRevisionId, partySize: 2, sampleCount: 2, stageOverrides: [], idempotencyKey: "test" });
    expect(preview.schemaVersion).toBe("2.0");
    expect(preview.combinations[0].members.find((item) => item.roleId === "pose")).toBeTruthy();
    expect(preview.combinations[0].members.filter((item) => item.roleId === "character")).toHaveLength(2);
    expect(preview.combinations[0].variableTraces).toEqual([]);
    const submitted = await client.submitPreview(preview.previewId, { combinationIds: [preview.combinations[0].combinationId], idempotencyKey: "submit" });
    expect(submitted.items).toHaveLength(1);
    expect(submitted.items[0].job.id).toContain("run_variation_program");
  });

  it("round-trips image semantics through the V2 Prompt Program preview contract", async () => {
    const imageSemantics = {
      characters: [{ prompt: "blue-haired girl", negativePrompt: "red hair", position: { x: 0.8, y: 0.45 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } }],
      preserveCharacterOrder: false,
      inpaint: { assetId: "ast_source_2", maskAssetId: "ast_mask_2", addOriginalImage: false },
      vibes: [{ assetId: "ast_vibe_2", informationExtracted: 0.75, strength: 0.45 }],
    };
    const snakeImageSemantics = {
      characters: [{ prompt: "blue-haired girl", negative_prompt: "red hair", position: { x: 0.8, y: 0.45 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } }],
      preserve_character_order: false,
      image_to_image: null,
      inpaint: { asset_id: "ast_source_2", mask_asset_id: "ast_mask_2", add_original_image: false },
      vibes: [{ asset_id: "ast_vibe_2", information_extracted: 0.75, strength: 0.45 }],
    };
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body));
      expect(body.image_request.image_semantics).toEqual(snakeImageSemantics);
      return new Response(JSON.stringify({
        schema_version: "2.0",
        preview_id: "vpre_semantics_1",
        program: { id: "vpg_1", revision_id: "vpgr_1", label: "Scene", checksum: "p" },
        prompt_schema: { id: "vps_1", revision_id: "vpsr_1", label: "Schema", checksum: "s" },
        master_seed: 12,
        sample_count: 1,
        image_request: { prompt: "base", input_asset_ids: [], image_model_selection_id: "ims_1", image_semantics: snakeImageSemantics },
        stage_overrides: [],
        combinations: [],
        created_at: "2026-01-01T00:00:00Z",
      }), { status: 200, headers: { "content-type": "application/json" } });
    });
    const client = createHttpVariationProgramApiClient({ fetchImpl, getToken: () => "token" });
    const preview = await client.createPreview({
      imageRequest: { prompt: "base", inputAssetIds: [], imageModelSelectionId: "ims_1", imageSemantics },
      programRevisionId: "vpgr_1",
      promptSchemaRevisionId: "vpsr_1",
      sampleCount: 1,
      stageOverrides: [],
      idempotencyKey: "variation-program-semantic-roundtrip",
    });
    expect(preview.imageRequest.imageSemantics).toEqual(imageSemantics);
  });

  it("maps the server-owned E02 Prompt Bundle DTO into identity-only browser data", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify([{
      id: "bundle-quiet-standing-portrait-film-v1",
      label: "静かな立ち姿・フィルム調",
      description: "E02 identity-only bundle",
      party_size: 1,
      available: true,
      unavailable_reasons: [],
      role_overrides: [
        { stage_id: "pose", role_id: "pose", slot_index: null, mode: "fixed", fixed_component_revision_id: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l", component: { component_id: "vpc_aDjR5PwKrKfPuaUcelrt1Lg7", component_revision_id: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l", revision: 1, component_kind: "selectable", role_id: "pose", namespace_path: "builtin/pose/1-person/standing", label: "立つ" } },
        { stage_id: "situation", role_id: "situation", slot_index: null, mode: "fixed", fixed_component_revision_id: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_", component: { component_id: "vpc_DotHKqhpC59sgInmuVN7wOO1", component_revision_id: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_", revision: 1, component_kind: "selectable", role_id: "situation", namespace_path: "builtin/situation/quiet", label: "静かな時間" } },
        { stage_id: "camera", role_id: "camera", slot_index: null, mode: "fixed", fixed_component_revision_id: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y", component: { component_id: "vpc_CI-0dOXpf8LMfVafxF0YcIbc", component_revision_id: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y", revision: 1, component_kind: "selectable", role_id: "camera", namespace_path: "builtin/camera/portrait", label: "顔のアップ" } },
        { stage_id: "expression", role_id: "expression", slot_index: 0, mode: "fixed", fixed_component_revision_id: "vpcr_634AQRZwxMCDNLlOEU_cqZOX", component: { component_id: "vpc_AlO0AhTFqVxB6d4DE2t8EST6", component_revision_id: "vpcr_634AQRZwxMCDNLlOEU_cqZOX", revision: 1, component_kind: "selectable", role_id: "expression", namespace_path: "builtin/expression/neutral", label: "自然な表情" } },
      ],
      fragments: [{ component_id: "vpc_LiEMx6rtv5oZizHYBgw_k_7P", component_revision_id: "vpcr_8uK_JJ72uxXkATR7guEiLttm", revision: 1, component_kind: "fragment", namespace_path: "builtin/snippet/quality/analog-film", label: "アナログフィルム" }],
    }]), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const [bundle] = await client.listPromptBundles!();
    expect(bundle).toMatchObject({ id: "bundle-quiet-standing-portrait-film-v1", label: "静かな立ち姿・フィルム調", partySize: 1, available: true, unavailableReasons: [] });
    expect(bundle.roleOverrides.map((item) => ({ stageId: item.stageId, roleId: item.roleId, slotIndex: item.slotIndex, revision: item.fixedComponentRevisionId, componentId: item.component.componentId, componentRevisionId: item.component.componentRevisionId, namespacePath: item.component.namespacePath, label: item.component.label }))).toEqual([
      { stageId: "pose", roleId: "pose", slotIndex: undefined, revision: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l", componentId: "vpc_aDjR5PwKrKfPuaUcelrt1Lg7", componentRevisionId: "vpcr_a4I9ZrCLK06DuLoawDzxfT7l", namespacePath: "builtin/pose/1-person/standing", label: "立つ" },
      { stageId: "situation", roleId: "situation", slotIndex: undefined, revision: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_", componentId: "vpc_DotHKqhpC59sgInmuVN7wOO1", componentRevisionId: "vpcr_HcMKUYOh7UIOmpQpYe-v1uX_", namespacePath: "builtin/situation/quiet", label: "静かな時間" },
      { stageId: "camera", roleId: "camera", slotIndex: undefined, revision: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y", componentId: "vpc_CI-0dOXpf8LMfVafxF0YcIbc", componentRevisionId: "vpcr_uC6YV0xx_60U46ChNLM3Ac3Y", namespacePath: "builtin/camera/portrait", label: "顔のアップ" },
      { stageId: "expression", roleId: "expression", slotIndex: 0, revision: "vpcr_634AQRZwxMCDNLlOEU_cqZOX", componentId: "vpc_AlO0AhTFqVxB6d4DE2t8EST6", componentRevisionId: "vpcr_634AQRZwxMCDNLlOEU_cqZOX", namespacePath: "builtin/expression/neutral", label: "自然な表情" },
    ]);
    expect(bundle.fragments).toEqual([{ componentId: "vpc_LiEMx6rtv5oZizHYBgw_k_7P", componentRevisionId: "vpcr_8uK_JJ72uxXkATR7guEiLttm", revision: 1, componentKind: "fragment", namespacePath: "builtin/snippet/quality/analog-film", label: "アナログフィルム" }]);
  });

  it("marks a malformed Prompt Bundle reference unavailable instead of filtering it into a partial bundle", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify([{
      id: "bundle-malformed",
      label: "Malformed Bundle",
      party_size: 1,
      available: true,
      unavailable_reasons: [],
      role_overrides: [{ stage_id: "pose", role_id: "pose", mode: "fixed", fixed_component_revision_id: "vpcr_pose", component: { component_id: "vpc_pose", revision: 1, component_kind: "selectable", role_id: "pose", namespace_path: "builtin/pose/1-person/standing", label: "立つ" } }],
      fragments: [],
    }]), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const [bundle] = await client.listPromptBundles!();
    expect(bundle.available).toBe(false);
    expect(bundle.unavailableReasons).toContain("invalid_bundle_projection");
    expect(bundle.roleOverrides).toEqual([]);
    expect(bundle.fragments).toEqual([]);
  });

  it("marks an explicitly non-array bundle field unavailable instead of treating it as empty", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify([{
      id: "bundle-malformed-shape",
      label: "Malformed Shape",
      party_size: 1,
      available: true,
      unavailable_reasons: [],
      role_overrides: {},
      fragments: [],
    }]), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createHttpVariationProgramApiClient({ fetchImpl });
    const [bundle] = await client.listPromptBundles!();
    expect(bundle.available).toBe(false);
    expect(bundle.unavailableReasons).toContain("invalid_bundle_projection");
    expect(bundle.roleOverrides).toEqual([]);
    expect(bundle.fragments).toEqual([]);
  });
});


it("maps canonical pose party_size for the built-in library picker", async () => {
  const client = createHttpVariationProgramApiClient({ fetchImpl: async () => new Response(JSON.stringify([{ component_id: "pose", component_kind: "selectable", role_id: "pose", namespace_path: "builtin/pose/pair", status: "active", latest_revision_id: "pose_r1", latest_revision: { component_revision_id: "pose_r1", component_id: "pose", label: "Pair", metadata: { kind: "pose", party_size: 2 } } }]), { status: 200, headers: { "content-type": "application/json" } }) });
  const components = await client.listComponents({ includeRevisions: true });
  expect(components[0].latestRevision?.metadata.partySizes).toEqual([2]);
});

it("Project設定と自然文をAPIのwire形式で扱う", async () => {
  const fetchImpl = vi.fn<typeof fetch>(async (url, init) => {
    if (String(url).endsWith("/project/settings")) return new Response(JSON.stringify({ prompt_profile_rules_enabled: init?.method === "PUT" }));
    const body = JSON.parse(String(init?.body));
    expect(body.natural_text).toBe("A calm scene.");
    return new Response(JSON.stringify({ component_id: "vpc_test", component_kind: "selectable", role_id: "character", namespace_path: "test", status: "active", latest_revision_id: "vpcr_test", latest_revision: { component_revision_id: "vpcr_test", natural_text: "A calm scene." } }));
  });
  const client = createHttpVariationProgramApiClient({ fetchImpl });
  expect(await client.getProjectSettings!()).toEqual({ promptProfileRulesEnabled: false });
  expect(await client.putProjectSettings!(true)).toEqual({ promptProfileRulesEnabled: true });
  expect(JSON.parse(String(fetchImpl.mock.calls[1][1]?.body))).toEqual({ prompt_profile_rules_enabled: true });
  const result = await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "test", label: "Test", templateSource: "test", naturalText: "A calm scene." });
  expect(result.latestRevision?.naturalText).toBe("A calm scene.");
});
