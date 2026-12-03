import { describe, expect, it, vi } from "vitest";
import { createHttpVideoApiClient } from "./videoClient";
import type { VideoPlanInput, VideoReusePlanInput } from "./videoTypes";

const settings: VideoPlanInput["settings"] = { durationMs: 5000, fps: 24, codec: "h264", audio: false, seed: 42, variation: 0.2, strength: 0.65, denoise: 0.35, stageValues: {} };
const input: VideoPlanInput = { source: "manual", prompt: "A quiet room", workflow: "wsl_h3", workflowVersion: "wfv_h3", renderProfile: "rpf_h3", generationModel: "gmd_h3", model: "lmd_prompt", adapter: "wad_runtime", settings, bindings: [] };
const refs: NonNullable<VideoPlanInput["versionRefs"]> = { system_instruction: { system_instruction_version_id: "siv_video", version: 1, checksum: "a".repeat(64) }, few_shot_set: { few_shot_set_version_id: "fsv_video", version: 1, checksum: "b".repeat(64) }, output_format: { output_format_version_id: "ofv_video", version: 1, checksum: "c".repeat(64), purpose: "video_prompt" } };

function fixture(response: unknown = {}) {
  const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify(response), { status: 200 }));
  return { client: createHttpVideoApiClient({ workspaceId: "wsp_video", projectId: "prj_video", fetchImpl }), fetchImpl, body: () => JSON.parse(String(fetchImpl.mock.calls.at(-1)?.[1]?.body)) };
}

describe("通常VideoのprofileとH3 LoRA契約", () => {
  it.each([
    { h3_lora: { adapter_id: "wad_age", strength: "bad" } },
    { h3_loras: [{ adapter_id: "wad_age", strength: 0.5 }, { adapter_id: "wad_age", strength: 0.6 }] },
    { h3_loras: "bad" },
  ])("saved malformed H3 LoRA data is rejected instead of being omitted: %j", async (selection) => {
    const { client } = fixture({ workflow_selection: selection });
    await expect(client.getPlan("vpl_video")).rejects.toMatchObject({ code: "invalid_request" });
  });

  it("profileの許可モデルだけを名前付き候補へ変換し、opaque IDを表示しない", async () => {
    const { client } = fixture([{ video_profile_id: "vpf_h3", label: "MiniMax H3", verification: "verified", enabled: true, native_h3: true, generation_model_ids: ["gmd_first", "gmd_second"], generation_model_options: [{ id: "gmd_first", label: "H3 Base" }, { id: "gmd_second", label: "gmd_second" }, { id: "gmd_other", label: "Other profile model" }], h3_lora_options: [{ id: "wad_age", label: "Age Slider" }, { id: "wad_ppp", label: "PPP" }, { id: "raw/path.safetensors", label: "Invalid" }], h3_lora_default_strength: 1 }]);
    expect((await client.listProfiles())[0]).toMatchObject({ modelId: "gmd_first", generationModelIds: ["gmd_first", "gmd_second"], generationModelOptions: [{ id: "gmd_first", label: "H3 Base" }, { id: "gmd_second", label: "MiniMax H3 · Model 2" }], h3LoraOptions: [{ id: "wad_age", label: "Age Slider" }, { id: "wad_ppp", label: "PPP" }], h3LoraDefaultStrength: 1 });
  });
  it("maps Relay profile metadata and rejects malformed method evidence", async () => {
    const { client } = fixture([
      { video_profile_id: "vpf_one", label: "Pika", enabled: true, native_h3: true, verification: "verified", generation_method: "pika_h3_flex", relay_hires: true, sampling_notice: "6 NFE notice", variant_group: "family.t2v" },
      { video_profile_id: "vpf_two", label: "Unknown", enabled: true, native_h3: true, verification: "verified", generation_method: "unknown" },
      { video_profile_id: "vpf_three", label: "Invalid", enabled: true, native_h3: true, verification: "verified", relay_hires: "true", variant_group: "../bad" },
    ]);
    const profiles = await client.listProfiles();
    expect(profiles[0]).toMatchObject({ generationMethod: "pika_h3_flex", relayHires: true, samplingNotice: "6 NFE notice", variantGroup: "family.t2v" });
    expect(profiles[1].generationMethod).toBe("unsupported");
    expect(profiles[2].generationMethod).toBe("unsupported");
    expect(profiles[2].variantGroup).toBeUndefined();
  });
  it("maps the VAE wire strictly and preserves the legacy request", async () => {
    const { client } = fixture([
      { video_profile_id: "vpf_a", native_h3: true, video_vae_id: "seamless_anime" },
      { video_profile_id: "vpf_b", native_h3: true, video_vae_id: null },
      { video_profile_id: "vpf_c", native_h3: true },
    ]);
    const profiles = await client.listProfiles();
    expect(profiles.map((p) => p.videoVaeId)).toEqual(["seamless_anime", "unsupported", undefined]);
    const request = fixture();
    await request.client.createManualPlan(input);
    expect(request.body().workflow_selection).not.toHaveProperty("h3_video_vae");
    await request.client.createManualPlan({ ...input, h3VideoVae: "seamless_anime" });
    expect(request.body().workflow_selection.h3_video_vae).toBe("seamless_anime");
  });
  it.each([false, true])("maps the exact verified canvas for Relay=%s", async (relay) => {
    const canvas = { width: 960, height: 544, frame_count: 124, fps: 24, final_width: relay ? 1920 : 960, final_height: relay ? 1088 : 544 };
    const { client } = fixture([{ video_profile_id: "vpf_canvas", label: "H3", enabled: true, native_h3: true, verification: "verified", relay_hires: relay, verified_canvas: canvas }]);
    expect((await client.listProfiles())[0]).toMatchObject({ verifiedCanvas: { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: canvas.final_width, finalHeight: canvas.final_height } });
  });
  it.each([
    null, [], {}, { width: true, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 1088 },
    { width: NaN, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 1088 },
    { width: 9999, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 1088 },
    { width: 960, height: 544, frame_count: 124, fps: 24, final_width: 1920 },
    { width: 960, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 544 },
    { width: 960, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 1088, extra: 1 },
  ])("fails closed for malformed verified_canvas: %j", async (canvas) => {
    const { client } = fixture([{ video_profile_id: "vpf_invalid", label: "H3", enabled: true, native_h3: true, verification: "verified", relay_hires: true, verified_canvas: canvas }]);
    const profile = (await client.listProfiles())[0];
    expect(profile.verifiedCanvasInvalid).toBe(true); expect(profile.verifiedCanvas).toBeUndefined();
  });
  it("rejects a Relay-sized final for a base profile or a missing Relay flag", async () => {
    const canvas = { width: 960, height: 544, frame_count: 124, fps: 24, final_width: 1920, final_height: 1088 };
    const { client } = fixture([
      { video_profile_id: "vpf_base", label: "Base", enabled: true, native_h3: true, verification: "verified", relay_hires: false, verified_canvas: canvas },
      { video_profile_id: "vpf_missing", label: "Missing", enabled: true, native_h3: true, verification: "verified", verified_canvas: canvas },
    ]);
    expect((await client.listProfiles()).map((profile) => profile.verifiedCanvasInvalid)).toEqual([true, true]);
  });
  it("writes certified source canvas to media_settings, not the final size", async () => {
    const { client, body } = fixture();
    await client.createManualPlan({ ...input, nativeH3: true, settings: { ...settings, width: 960, height: 544, fps: 24, durationMs: 5167, denoise: 1 } });
    expect(body().media_settings).toMatchObject({ width: 960, height: 544, fps: 24, duration_ms: 5167 });
  });
  it("keeps an absent verified_canvas as legacy metadata", async () => {
    const { client } = fixture([{ video_profile_id: "vpf_legacy", label: "H3", enabled: true, native_h3: true, verification: "verified" }]);
    expect((await client.listProfiles())[0].verifiedCanvasInvalid).toBeUndefined();
  });
  it.each([{ native_h3: false, verification: "verified" }, { native_h3: true, verification: "unverified" }, { native_h3: true, verification: "blocked" }])("非対応profileにはLoRAを公開しない: %j", async (evidence) => {
    const { client } = fixture([{ video_profile_id: "vpf_other", label: "Other video", enabled: true, ...evidence, generation_model_ids: [], generation_model_options: [{ id: "gmd_foreign", label: "Foreign" }], h3_lora_options: [{ id: "wad_age", label: "Age Slider" }] }]);
    expect((await client.listProfiles())[0]).toMatchObject({ generationModelIds: [], generationModelOptions: [], h3LoraOptions: [] });
  });
  it.each(["manual", "natural"] as const)("%s planはruntime adapterとLoRAを分けて送信する", async (source) => {
    const { client, body } = fixture({ workflow_selection: { h3_lora: { adapter_id: "wad_age", strength: 0.7 } } });
    const selected = { ...input, source, request: "A quiet room", h3Lora: { adapterId: "wad_age", strength: 0.7 } };
    if (source === "manual") expect(await client.createManualPlan(selected)).toMatchObject({ h3Lora: selected.h3Lora });
    else await client.createNaturalPlan(selected);
    expect(body().workflow_selection).toMatchObject({ generation_model_id: "gmd_h3", adapter_id: "wad_runtime", h3_lora: { adapter_id: "wad_age", strength: 0.7 } });
  });
  it("未選択ではLoRAを自動適用しない", async () => {
    const { client, body } = fixture();
    // 既存planのhashを変えないため、null指定も未指定と同じwireにする。
    for (const h3Lora of [undefined, null]) {
      await client.createManualPlan({ ...input, h3Lora });
      expect(body().workflow_selection).not.toHaveProperty("h3_lora");
    }
  });
  it("動画recommendationは既存Preset revision pinとnullable switch envelopeで送る", async () => {
    const { client, body } = fixture();
    await client.createManualPlan({ ...input, recommendationPresetRefs: [{ presetId: "pst_video_rec01", presetRevision: 2 }], recommendationSwitches: { model: { settingsEnabled: true, promptEnabled: false }, loras: { wad_age: { settingsEnabled: true, promptEnabled: true } } } });
    expect(body()).toMatchObject({ recommendation_preset_refs: [{ preset_id: "pst_video_rec01", preset_revision: 2 }], recommendation_switches: { model: { settings_enabled: true, prompt_enabled: false }, loras: { wad_age: { settings_enabled: true, prompt_enabled: true } } } });
  });
  it("再利用planにも現在のLoRAと強度を保存する", async () => {
    const { client, body } = fixture();
    const reuse: VideoReusePlanInput = { ...input, sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Keep the lighting", provider: "llp_prompt", versionRefs: refs, h3Lora: { adapterId: "wad_ppp", strength: 1 } };
    await client.reusePlan("vpl_video", reuse);
    expect(body().workflow_selection).toMatchObject({ adapter_id: "wad_runtime", h3_lora: { adapter_id: "wad_ppp", strength: 1 } });
    expect(body()).not.toHaveProperty("prompt");
  });
  it.each([
    { frame_interpolation: true, target_fps: 48, upscale: true, scale: 2 },
    { frame_interpolation: false, target_fps: null, upscale: false, scale: null },
  ])("reuse API keeps the postprocess snapshot exactly (%j)", async (postprocess) => {
    const { client, body } = fixture();
    const reuse: VideoReusePlanInput = { ...input, sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Keep the shot", provider: "llp_prompt", versionRefs: refs, settings: { ...settings, postprocess } };
    await client.reusePlan("vpl_video", reuse);
    expect(body().media_settings).toEqual(expect.objectContaining({ postprocess }));
  });
  it.each([Number.NaN, Number.POSITIVE_INFINITY, -0.1, 2.1])("範囲外・非有限の強度を送信前に拒否する: %s", async (strength) => {
    const { client, fetchImpl } = fixture();
    await expect(client.createManualPlan({ ...input, h3Lora: { adapterId: "wad_age", strength } })).rejects.toThrow("strength from 0 to 2");
    expect(fetchImpl).not.toHaveBeenCalled();
  });
});

it("native H3は未対応Strengthを送らず、Denoise・Audio・独立LoRAを固定する", async () => {
  const { client, body } = fixture();
  const native = { ...input, nativeH3: true, h3Lora: { adapterId: "wad_age", strength: 1 }, settings: { ...settings, width: 1344, height: 768, durationMs: 1625 } };
  await client.createManualPlan(native);
  expect(body().workflow_selection.named_parameters).not.toContainEqual(expect.objectContaining({ name: "strength" }));
  expect(body().workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "denoise", value: 0.35 }, { name: "audio", value: false }]));
  expect(body().workflow_selection.h3_lora).toEqual({ adapter_id: "wad_age", strength: 1 });
  await client.reusePlan("vpl_video", { ...native, sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Quiet light", provider: "llp_prompt", versionRefs: refs });
  expect(body().workflow_selection.named_parameters).not.toContainEqual(expect.objectContaining({ name: "strength" }));
  await client.createManualPlan(input);
  expect(body().workflow_selection.named_parameters).toContainEqual({ name: "strength", value: 0.65 });
});

it("H3設定拒否は安全な説明に変換し、server detailをUIへ漏らさない", async () => {
  const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ error: { code: "video_settings_unsupported", message: "private server detail" } }), { status: 422 }));
  const client = createHttpVideoApiClient({ workspaceId: "wsp_video", projectId: "prj_video", fetchImpl });
  await expect(client.createManualPlan(input)).rejects.toThrow("H3 settings are unsupported");
  await expect(client.createManualPlan(input)).rejects.not.toThrow("private server detail");
});

it("HTTPのreuse/getPlan/historyからseedとdenoiseを復帰し、次のGenerateへ同じ値を送る", async () => {
  const response = { video_plan_id: "vpl_h3", mode: "manual", prompt: "Quiet light", media_settings: { width: 1344, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: { enabled: false, codec: "none" } }, workflow_selection: { named_parameters: [{ name: "seed", value: 7301011 }, { name: "denoise", value: 0.7 }] } };
  const { client, body } = fixture(response);
  const reuse = { ...input, nativeH3: true, sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Quiet light", provider: "llp_prompt", versionRefs: refs };
  const restored = await client.reusePlan("vpl_h3", reuse);
  expect(restored.settings).toMatchObject({ width: 1344, height: 768, durationMs: 1625, denoise: 0.7, seed: 7301011 });
  expect((await client.getPlan("vpl_h3")).settings).toEqual(restored.settings);
  const history = fixture({ items: [response] });
  expect((await history.client.listHistory()).items[0]).toMatchObject({ settings: restored.settings });
  await client.createManualPlan({ ...input, nativeH3: true, settings: restored.settings });
  expect(body().workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "seed", value: 7301011 }, { name: "denoise", value: 0.7 }]));
  // responseを受け取る通常作成でも古いfallbackInputの0.35/42へ戻さない。
  expect((await client.createManualPlan({ ...input, nativeH3: true })).settings).toEqual(restored.settings);
});

it.each(["manual", "natural", "reuse"] as const)("%sはProject所有revisionを独立したpinで送り、旧未所属planへpinを捏造しない", async (mode) => {
  const { client, body } = fixture();
  const pin = { artifactId: "pdr_video_ownership", revisionId: "prv_video_saved", revisionChecksum: "a".repeat(64) };
  const selected = { ...input, creationArtifactPin: pin };
  if (mode === "manual") await client.createManualPlan(selected);
  else if (mode === "natural") await client.createNaturalPlan({ ...selected, source: "natural", request: "Quiet scene" });
  else await client.reusePlan("vpl_video", { ...selected, sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64), naturalRequest: "Quiet scene", provider: "llp_prompt", versionRefs: refs });
  expect(body().creation_artifact_pin).toEqual({ artifact_id: pin.artifactId, revision_id: pin.revisionId, revision_checksum: pin.revisionChecksum });
  await client.createManualPlan(input);
  expect(body()).not.toHaveProperty("creation_artifact_pin");
});

it.each([
  { name: "C Pika Relay", generation_method: "pika_h3_flex", relay_hires: true, video_vae_id: "official" },
  { name: "normal", generation_method: "h3", relay_hires: false, video_vae_id: "official" },
  { name: "FastTail", generation_method: "h3_fast_tail", relay_hires: false, video_vae_id: "official" },
  { name: "Relay", generation_method: "h3", relay_hires: true, video_vae_id: "official" },
  { name: "Seamless", generation_method: "h3_fast_tail", relay_hires: true, video_vae_id: "seamless_anime" },
])("認定 $name は古いgeneric overridesを送らない", async (variant) => {
  const raw = { video_profile_id: "vpf_pikarelay_937a28586e90f39afca7", label: variant.name, enabled: true, verification: "verified", native_h3: true, mode: "T2VA", input_roles: [], supported_binding_roles: [], generation_model_ids: ["gmd_h3"], ...variant, verified_canvas: { width: 960, height: 544, frame_count: 124, fps: 24, final_width: variant.relay_hires ? 1920 : 960, final_height: variant.relay_hires ? 1088 : 544 } };
  const profile = (await fixture([raw]).client.listProfiles())[0];
  expect(profile).toMatchObject({ nativeH3: true, generationMethod: variant.generation_method, relayHires: variant.relay_hires, inputRoles: [], verification: "verified" });
  const { client, body } = fixture();
  await client.createManualPlan({ ...input, nativeH3: profile.nativeH3, h3VideoVae: variant.video_vae_id === "seamless_anime" ? "seamless_anime" : undefined,
    settings: { ...settings, width: 960, height: 544, fps: 24, durationMs: 5167, denoise: 1, audio: true, audioCodec: "mp3", sampleRateHz: 48000, channels: 2, cfg: 4 },
    namedParameters: [{ name: "strength", value: 0.65 }, { name: "variation", value: 0.2 }, { name: "cfg", value: 4 }, { name: "seed", value: 42 }],
    stageSettings: [{ stage: "legacy", enabled: true, strength: 0.65, denoise: 0.35, seed: 42 }] });
  const wire = body();
  expect(wire.media_settings).toMatchObject({ width: 960, height: 544, fps: 24, duration_ms: 5167, audio: { enabled: true, codec: "aac" } });
  expect(wire.media_settings.audio).not.toHaveProperty("sample_rate_hz");
  expect(wire.media_settings.audio).not.toHaveProperty("channels");
  expect(wire.workflow_selection.stage_settings).toEqual([]);
  expect(wire.workflow_selection.named_parameters.map((item: { name: string }) => item.name)).toEqual(["seed", "width", "height", "fps", "duration_ms", "denoise", "audio"]);
  expect(wire.workflow_selection.named_parameters).toContainEqual({ name: "denoise", value: 1 });
  expect(wire.workflow_selection.h3_video_vae).toBe(variant.video_vae_id === "seamless_anime" ? "seamless_anime" : undefined);
});

it("非H3ではgeneric overridesを保持し、H3の矛盾した明示controlsは拒否する", async () => {
  const { client, body } = fixture();
  const generic = { ...input, settings: { ...settings, audio: true, sampleRateHz: 44100, channels: 1 }, namedParameters: [{ name: "variation", value: 0.7 }], stageSettings: [{ stage: "main", enabled: true, strength: 0.6, denoise: 0.35, seed: 42 }] };
  await client.createManualPlan(generic);
  expect(body().workflow_selection.named_parameters).toEqual(expect.arrayContaining([{ name: "strength", value: 0.65 }, { name: "variation", value: 0.7 }]));
  expect(body().workflow_selection.stage_settings).toHaveLength(1);
  expect(body().media_settings.audio).toMatchObject({ sample_rate_hz: 44100, channels: 1 });
  await expect(client.createManualPlan({ ...input, nativeH3: true, namedParameters: [{ name: "width", value: 123 }] })).rejects.toMatchObject({ code: "invalid_request" });
  await expect(client.createManualPlan({ ...input, nativeH3: true, namedParameters: [{ name: "unsupported", value: 1 }] })).rejects.toMatchObject({ code: "invalid_request" });
});

it("H3 revision reuseはgeneric音声設定を除き、有効なLoRAとrole bindingを維持する", async () => {
  const { client, body } = fixture();
  await client.reusePlan("vpl_video", { ...input, nativeH3: true,
    sourcePromptRevisionId: "prv_video", expectedSourcePlanChecksum: "d".repeat(64), expectedSourceRevisionChecksum: "e".repeat(64),
    naturalRequest: "Public robot action", provider: "llp_prompt", versionRefs: refs,
    h3Lora: { adapterId: "wad_valid_lora", strength: 0.7 },
    bindings: [{ role: "first_frame", label: "Frame", mediaKind: "picture", mimeType: "image/png", assetId: "ast_public_frame", sourceChecksum: "a".repeat(64) }],
    settings: { ...settings, audio: true, denoise: 1, audioCodec: "opus", sampleRateHz: 44100, channels: 1 },
    namedParameters: [{ name: "strength", value: 0.7 }, { name: "variation", value: 0.4 }] });
  expect(body().workflow_selection.h3_lora).toEqual({ adapter_id: "wad_valid_lora", strength: 0.7 });
  expect(body().asset_bindings).toEqual([expect.objectContaining({ role: "first_frame", source_id: "ast_public_frame" })]);
  expect(body().media_settings.audio).toEqual({ enabled: true, codec: "aac" });
  expect(body().workflow_selection.named_parameters).not.toEqual(expect.arrayContaining([expect.objectContaining({ name: "strength" })]));
});
