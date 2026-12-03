import { describe, expect, it, vi } from "vitest";
import { mapImageSemantics, snakeImageSemantics } from "./imageGenerationSemantics";
import { imageRegionPlanIssue, mapImageRegionPlan, regionBoxIssue, snakeImageRegionPlan } from "./imageRegionSemantics";
import { createHttpImageGenerationApiClient } from "./imageGenerationClient";
import { buildImageEditRequest, imageEditNeedsMeteredConfirmation, imageEditOperationReason } from "./imageEditSemantics";
import type { ImageGenerationCatalog, ImageRegionPlan, ImageStructuredCapabilities } from "./imageGenerationTypes";

const box = { x: 0.1, y: 0.2, width: 0.3, height: 0.4 };
const capabilities: ImageStructuredCapabilities = { regionLayout: true, regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"], multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "unsupported", vibeTransfer: false, maxVibes: 0, alphaOutput: false };
const plan: ImageRegionPlan = { schemaVersion: 1, kind: "edit", targetAspectRatio: "4:3", regions: [
  { regionId: "new", operation: "create", description: 'A "red" flower [in brackets]', targetBox: box },
  { regionId: "anchor", operation: "keep", description: "Keep face", sourceAssetId: "ast_source", sourceBox: box, targetBox: box },
  { regionId: "move", operation: "move", description: "Move cup", sourceAssetId: "ast_source", sourceBox: box, targetBox: { ...box, x: 0.4 } },
  { regionId: "replace", operation: "replace", description: "Blue coat", sourceAssetId: "ast_other", sourceBox: box, targetBox: box },
  { regionId: "remove", operation: "remove", description: "Remove cup", sourceAssetId: "ast_source", sourceBox: box },
] };

describe("provider-neutral region contract", () => {
  it("roundtrips every operation, stable order, source and target without provider keys", () => {
    const semantics = { characters: [], preserveCharacterOrder: true, vibes: [], regionPlan: plan };
    expect(mapImageSemantics(snakeImageSemantics(semantics))).toEqual(semantics);
    expect(mapImageRegionPlan(plan)).toEqual(plan);
    expect(snakeImageRegionPlan(plan)).not.toHaveProperty("bbox");
    expect(imageRegionPlanIssue(plan, { capabilities, aspectRatio: "4:3" })).toBeUndefined();
  });
  it("roundtrips per-character regions beside the shared prompt", () => {
    const semantics = {
      characters: [
        { label: "left", prompt: "left character", negativePrompt: "", position: { x: 0.25, y: 0.5 }, region: { x: 0, y: 0, width: 0.5, height: 1 } },
        { label: "right", prompt: "right character", negativePrompt: "", position: { x: 0.75, y: 0.5 }, region: { x: 0.5, y: 0, width: 0.5, height: 1 } },
      ],
      preserveCharacterOrder: true,
      vibes: [],
    };
    expect(mapImageSemantics(snakeImageSemantics(semantics))).toEqual(semantics);
  });
  it("omits absent region plans to preserve legacy request digests", () => {
    expect(snakeImageSemantics({ characters: [], preserveCharacterOrder: true, vibes: [] })).not.toHaveProperty("region_plan");
  });
  it("keeps Canvas sources unbound until server adoption", () => {
    const draft = { ...plan, regions: plan.regions.map(({ sourceAssetId: _source, ...row }) => row) };
    expect(imageRegionPlanIssue(draft, { capabilities, allowUnboundSource: true })).toBeUndefined();
    expect(imageRegionPlanIssue(draft)).toMatch(/source image/);
    expect(snakeImageRegionPlan(draft).regions).toEqual(expect.arrayContaining([expect.not.objectContaining({ source_asset_id: expect.anything() })]));
  });
  it.each([
    { ...box, x: NaN }, { ...box, y: Infinity }, { ...box, x: true as unknown as number },
    { ...box, width: 0 }, { ...box, width: -0.5 }, { ...box, x: 0.9 }, { ...box, width: 0.00001 },
  ])("rejects invalid or quantized-empty coordinates %j", (value) => expect(regionBoxIssue(value)).toBeTruthy());
  it("matches decimal half-up boundaries without accepting an out-of-frame epsilon", () => {
    expect(regionBoxIssue({ x: 0.1, y: 0.2, width: 0.9, height: 0.8 })).toBeUndefined();
    expect(regionBoxIssue({ x: 0.9, y: 0, width: 0.1000000001, height: 1 })).toMatch(/inside/);
    expect(regionBoxIssue({ x: 0.0005, y: 0, width: 0.0001, height: 1 })).toMatch(/too small/);
    expect(regionBoxIssue({ x: 1e-7, y: 0, width: 0.1, height: 1 })).toBeUndefined();
  });
  it("rejects mismatch, duplicate ids, unsupported operations and mixed structured inputs", () => {
    expect(imageRegionPlanIssue(plan, { capabilities, aspectRatio: "1:1" })).toMatch(/aspect ratio differ/);
    expect(imageRegionPlanIssue(plan, { capabilities: { ...capabilities, regionEdit: false } })).toMatch(/does not support/);
    expect(imageRegionPlanIssue(plan, { capabilities: { ...capabilities, regionOperations: ["create"] } })).toMatch(/keep/);
    expect(imageRegionPlanIssue({ ...plan, regions: [plan.regions[0], plan.regions[0]] })).toMatch(/unique/);
    expect(imageRegionPlanIssue(plan, { semantics: { characters: [], preserveCharacterOrder: true, vibes: [], inpaint: { assetId: "ast_source", maskAssetId: "ast_mask", addOriginalImage: true } } })).toMatch(/cannot be combined/);
  });
  it("does not silently drop malformed restored rows", () => {
    expect(() => mapImageRegionPlan({ ...snakeImageRegionPlan(plan), regions: [{ operation: "unknown" }] })).toThrow();
    expect(() => mapImageRegionPlan({ ...snakeImageRegionPlan(plan), regions: [{ region_id: "bad", operation: "create", description: "bad", target_box: { ...box, x: "0.1" } }] })).toThrow();
  });
  it("maps catalog flags and serializes a real neutral request without seed/negative/mask", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (url) => new Response(JSON.stringify(String(url).endsWith("catalog") ? { available: true, selections: [{ image_model_selection_id: "ims_region", label: "Region model", available: true, structured_capabilities: { region_layout: true, region_edit: true, region_operations: capabilities.regionOperations, inpaint_mode: "unsupported" } }] } : { run_id: "run_region", status: "queued" }), { status: 200 }));
    const api = createHttpImageGenerationApiClient({ fetchImpl });
    const catalog = await api.getImageGenerationCatalog!();
    expect(catalog.selections[0].structuredCapabilities).toMatchObject(capabilities);
    await api.createGeneration({ prompt: "Edit composition", idempotencyKey: "region-wire-test", inputAssetIds: ["ast_source", "ast_other"], imageModelSelectionId: "ims_region", imageSemantics: { characters: [], preserveCharacterOrder: true, vibes: [], regionPlan: plan }, generationSettings: { aspect_ratio: "4:3", grounding: false, resolution: "1k" }, acceptMeteredGeneration: true });
    const request = JSON.parse(String(fetchImpl.mock.calls[1][1]?.body));
    expect(request.image_semantics.region_plan).toEqual(snakeImageRegionPlan(plan));
    expect(request).not.toHaveProperty("seed"); expect(request).not.toHaveProperty("negative_prompt"); expect(request).not.toHaveProperty("mask");
  });
  it("shares direct edit semantics while keeping native inpaint unavailable", () => {
    const selection = { imageModelSelectionId: "ims_region", label: "Region", available: true, issues: [], controls: [], defaults: {}, maxReferenceAssets: 10, structuredCapabilities: capabilities };
    expect(imageEditOperationReason("region_edit", selection)).toBeUndefined();
    expect(imageEditOperationReason("inpaint", selection)).toMatch(/does not support/);
    const unbound = { ...plan, regions: [{ regionId: "keep", operation: "keep" as const, description: "Keep face", sourceBox: box, targetBox: box }] };
    expect(buildImageEditRequest({ operation: "region_edit", instruction: "Keep face", selection, sourceAssetId: "ast_canonical", regionPlan: unbound, generationSettings: { grounding: false }, acceptMeteredGeneration: true, idempotencyKey: "region-direct-test" }).imageSemantics?.regionPlan?.regions[0].sourceAssetId).toBe("ast_canonical");
  });
  it("does not apply the legacy cloud billing fallback to an explicitly local executor", () => {
    const local = { imageModelSelectionId: "ims_qwen_local", label: "Local", available: true, issues: [], controls: [], defaults: {}, executorKind: "remote_image", transport: "local" as const, maxReferenceAssets: 10, genericReferenceRequiresMeteredConfirmation: false, requiresMeteredConfirmation: false };
    const catalog = { ...({ selections: [], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "" } as ImageGenerationCatalog) };
    expect(imageEditNeedsMeteredConfirmation(catalog, local, "ai_edit")).toBe(false);
    expect(imageEditNeedsMeteredConfirmation(catalog, { ...local, transport: undefined }, "ai_edit")).toBe(true);
  });
});
