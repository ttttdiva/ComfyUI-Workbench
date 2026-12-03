import { describe, expect, it } from "vitest";
import {
  CANVAS_MATERIAL_DISABLED_REASONS,
  projectCanvasMaterial,
  projectCanvasMaterials,
  projectGalleryItem,
  projectLibraryAsset,
  projectPreset,
  projectSequenceOutput,
  projectTemplate,
  sortCanvasMaterialsNewestFirst,
  type CanvasLibraryAssetSource,
} from "./canvasMaterials";

const readyAsset: CanvasLibraryAssetSource = {
  assetId: "ast_material_ready",
  label: "Reference portrait",
  mediaType: "picture",
  mimeType: "image/png",
  state: "ready",
  checksum: "a".repeat(64),
  contentUrl: "/api/v1/assets/ast_material_ready/content",
  thumbnailUrl: "/api/v1/assets/ast_material_ready/thumbnail",
  createdAt: "2026-08-31T00:00:00Z",
};

describe("Canvas Materials projection", () => {
  it("projects a ready Library Asset without copying transport details", () => {
    const material = projectLibraryAsset(readyAsset);
    expect(material).toMatchObject({
      key: "asset:ast_material_ready",
      origin: "asset",
      title: "Reference portrait",
      sourceType: "asset",
      sourceId: "ast_material_ready",
      assetId: "ast_material_ready",
      sourceChecksum: "a".repeat(64),
      mediaType: "picture",
      mimeType: "image/png",
      previewUrl: "/api/v1/assets/ast_material_ready/content",
      thumbnailUrl: "/api/v1/assets/ast_material_ready/thumbnail",
      placeable: true,
    });
    expect(material).not.toHaveProperty("contentUrl");
    expect(material).not.toHaveProperty("checksum");
  });

  it("prefers immutable OutputVersion lineage over an associated Asset", () => {
    const material = projectGalleryItem({
      id: "gal_generated_material",
      title: "Generated frame",
      outputVersionId: "outv_generated_material",
      assetId: "ast_generated_material",
      sourceChecksum: "b".repeat(64),
      mediaType: "picture",
      mimeType: "image/webp",
      contentUrl: "/api/v1/assets/ast_generated_material/content",
      createdAt: "2026-08-31T00:00:01Z",
    }, "generated");
    expect(material).toMatchObject({
      key: "generated:outv_generated_material",
      origin: "generated",
      sourceType: "output_version",
      sourceId: "outv_generated_material",
      outputVersionId: "outv_generated_material",
      assetId: "ast_generated_material",
      createdAt: "2026-08-31T00:00:01Z",
      placeable: true,
    });
  });

  it.each([
    ["trashed", CANVAS_MATERIAL_DISABLED_REASONS.assetTrashed],
    ["quarantined", CANVAS_MATERIAL_DISABLED_REASONS.assetQuarantined],
    ["uploading", CANVAS_MATERIAL_DISABLED_REASONS.assetNotReady],
  ] as const)("fails closed for an Asset in %s state", (state, reason) => {
    const material = projectLibraryAsset({ ...readyAsset, state });
    expect(material.placeable).toBe(false);
    expect(material.disabledReason).toBe(reason);
  });

  it("rejects missing sources and raw URL/path/credential transport fields", () => {
    const missing = projectCanvasMaterial({ id: "draft_without_source", title: "Draft" }, "history");
    expect(missing).toMatchObject({ placeable: false, disabledReason: CANVAS_MATERIAL_DISABLED_REASONS.sourceMissing });

    const unsafe = projectCanvasMaterial({
      ...readyAsset,
      rawUrl: "https://foreign.invalid/private.png",
      path: "C:\\secret\\asset.png",
      credential: "bearer-do-not-copy",
    }, "asset");
    expect(unsafe.placeable).toBe(false);
    expect(unsafe.disabledReason).toBe(CANVAS_MATERIAL_DISABLED_REASONS.unsafeSource);
    expect(unsafe).not.toHaveProperty("rawUrl");
    expect(unsafe).not.toHaveProperty("path");
    expect(unsafe).not.toHaveProperty("credential");
  });

  it("rejects an external or signed preview route even when the source id is valid", () => {
    const material = projectCanvasMaterial({
      assetId: "ast_external_preview",
      title: "External preview",
      mimeType: "image/png",
      previewUrl: "https://foreign.invalid/preview.png?token=secret",
    }, "asset");
    expect(material).toMatchObject({ placeable: false, disabledReason: CANVAS_MATERIAL_DISABLED_REASONS.unsafePreview });
  });

  it("fails closed for malformed canonical IDs or checksums", () => {
    expect(projectCanvasMaterial({ assetId: "asset-not-opaque", title: "Bad asset" }, "asset")).toMatchObject({
      placeable: false,
      disabledReason: CANVAS_MATERIAL_DISABLED_REASONS.invalidSource,
    });
    expect(projectCanvasMaterial({ outputVersionId: "outv_valid_material", checksum: "not-a-sha", title: "Bad output" }, "generated")).toMatchObject({
      placeable: false,
      disabledReason: CANVAS_MATERIAL_DISABLED_REASONS.invalidSource,
    });
  });

  it("projects Sequence outputs and canonical preset attachments as output_version", () => {
    const output = projectSequenceOutput({
      outputVersionId: "outv_storyboard_material",
      assetId: "ast_storyboard_material",
      sourceChecksum: "c".repeat(64),
      title: "Opening scene",
      mediaType: "video",
      mimeType: "video/mp4",
      previewUrl: "/api/v1/assets/ast_storyboard_material/content",
    });
    expect(output).toMatchObject({ origin: "storyboard", sourceType: "output_version", sourceId: "outv_storyboard_material", placeable: true });

    const preset = projectPreset({
      presetId: "pst_material",
      revisionId: "psr_material_2",
      name: "Warm portrait preset",
      attachments: [
        { sourceType: "asset", assetId: "ast_old", label: "old" },
        { sourceType: "output_version", outputVersionId: "outv_preset_material", assetId: "ast_preset_material", checksum: "d".repeat(64) },
      ],
    });
    expect(preset).toMatchObject({ key: "preset:pst_material", origin: "preset", title: "Warm portrait preset", sourceType: "output_version", sourceId: "outv_preset_material", placeable: true });
  });

  it("projects a Template from nested Storyboard references and disables source-free templates", () => {
    const template = projectTemplate({
      templateId: "tpl_material",
      name: "Two-shot template",
      items: [{
        title: "Shot one",
        referenceBindings: [{ sourceType: "output_version", sourceId: "outv_template_material", outputVersionId: "outv_template_material", sourceChecksum: "e".repeat(64) }],
      }],
    });
    expect(template).toMatchObject({ key: "template:tpl_material", origin: "template", sourceType: "output_version", sourceId: "outv_template_material", placeable: true });

    const empty = projectTemplate({ templateId: "tpl_empty", name: "No source" });
    expect(empty).toMatchObject({ key: "template:tpl_empty", origin: "template", placeable: false, disabledReason: CANVAS_MATERIAL_DISABLED_REASONS.sourceMissing });
  });

  it("projects tray collections in stable origin order and does not mutate input", () => {
    const assets = Object.freeze([readyAsset]);
    const materials = projectCanvasMaterials({
      assets,
      generated: [{ id: "gen", outputVersionId: "outv_gen", title: "Generated" }],
      history: [{ id: "hist", assetId: "ast_hist", title: "History" }],
      storyboardOutputs: [{ outputVersionId: "outv_story", title: "Storyboard" }],
      presets: [{ presetId: "pst", name: "Preset", attachments: [{ sourceType: "asset", assetId: "ast_pst" }] }],
      templates: [{ templateId: "tpl", name: "Template", items: [] }],
    });
    expect(materials.map((material) => material.origin)).toEqual(["asset", "generated", "history", "storyboard", "preset", "template"]);
    expect(assets[0]).toBe(readyAsset);
  });

  it("orders materials by canonical creation time without inventing missing timestamps", () => {
    const materials = [
      { key: "old", origin: "history" as const, title: "Old", createdAt: "2026-10-01T00:00:00Z", placeable: true },
      { key: "latest", origin: "generated" as const, title: "Latest", createdAt: "2026-10-05T00:00:00Z", placeable: true },
      { key: "untimed", origin: "history" as const, title: "Untimed", placeable: true },
    ];
    expect(sortCanvasMaterialsNewestFirst(materials).map((material) => material.key)).toEqual(["latest", "old", "untimed"]);
    expect(materials.map((material) => material.key)).toEqual(["old", "latest", "untimed"]);
  });
});
