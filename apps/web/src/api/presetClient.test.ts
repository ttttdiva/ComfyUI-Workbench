import { describe, expect, it, vi } from "vitest";
import { createHttpPresetApiClient, parsePresetImport, serializePresetExport } from "./presetClient";

function response(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), { status, headers: { "content-type": "application/json" } });
}

describe("preset HTTP client", () => {
  it("fetches an exact immutable Preset revision instead of the current revision", async () => {
    const fetchImpl = vi.fn(async (url: RequestInfo | URL) => {
      expect(String(url)).toContain("/api/v1/presets/pst_12345678/revisions/1");
      return response({ preset_id: "pst_12345678", revision_id: "psr_12345678", revision: 1, workspace_id: "wsp_12345678", project_id: "prj_12345678", owner_principal_id: "prn_12345678", name: "Pinned", description: "", prompt: "", image_settings: {}, generation_settings: {}, attachments: [], metadata: {}, checksum: "a".repeat(64), created_at: "2026-01-01T00:00:00Z" });
    });
    const client = createHttpPresetApiClient({ fetchImpl });
    await expect(client.getRevision?.("pst_12345678", 1)).resolves.toMatchObject({ presetId: "pst_12345678", revision: 1, revisionId: "psr_12345678" });
  });

  it("maps revisions and uses sparse snake_case patch fields", async () => {
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      expect(init?.method).toBe("PATCH");
      expect(JSON.parse(String(init?.body))).toEqual({ image_settings: { cfg: 6 } });
      return response({ preset_id: "pst_12345678", revision_id: "psr_12345678", revision: 2, workspace_id: "wsp_12345678", project_id: "prj_12345678", owner_principal_id: "prn_12345678", name: "Base", description: "", prompt: "", image_settings: { cfg: 6 }, generation_settings: {}, attachments: [], metadata: {}, checksum: "a".repeat(64), created_at: "2026-01-01T00:00:00Z" });
    });
    const client = createHttpPresetApiClient({ fetchImpl });
    const value = await client.patch("pst_12345678", { imageSettings: { cfg: 6 } }, 1);
    expect(value.presetId).toBe("pst_12345678");
    expect(value.revision).toBe(2);
  });

  it("maps ordered stack resolution and local override", async () => {
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, init?: RequestInit) => {
      expect(JSON.parse(String(init?.body))).toEqual({ preset_ids: ["pst_12345678"], local_override: { prompt: "local" } });
      return response({ prompt: "local", image_settings: {}, generation_settings: {}, attachments: [], layers: ["pst_12345678"], checksum: "b".repeat(64) });
    });
    const client = createHttpPresetApiClient({ fetchImpl });
    const resolved = await client.resolve({ presetIds: ["pst_12345678"], localOverride: { prompt: "local" } });
    expect(resolved.layers).toEqual(["pst_12345678"]);
    expect(resolved.prompt).toBe("local");
  });

  it("round-trips the versioned export without scope identities or asset ids", () => {
    const payload = serializePresetExport([{
      presetId: "pst_secret",
      revisionId: "psr_secret",
      revision: 3,
      workspaceId: "wsp_secret",
      projectId: "prj_secret",
      ownerPrincipalId: "prn_secret",
      name: "Editorial light",
      description: "A reusable setup",
      prompt: { positive: "soft light", negative: "hard shadows", legacy_url: "https://example.invalid/raw" },
      imageSettings: { size_preset_id: "normal_square", workspace_id: "wsp_secret" },
      generationSettings: { guidance: 6, graph: { nodes: [1] }, provider_payload: { hidden: true } },
      attachments: [{ assetId: "ast_secret", checksum: "a".repeat(64), role: "reference" }],
      modelId: "sel_model",
      modelFamily: "local",
      metadata: { raw_provider_payload: "do-not-export", source: "create" },
      checksum: "b".repeat(64),
      createdAt: "2026-01-01T00:00:00Z",
    }]);
    expect(payload).toContain("generation-studio-preset/v1");
    expect(payload).not.toContain("wsp_secret");
    expect(payload).not.toContain("ast_secret");
    expect(payload).not.toContain("raw_provider_payload");
    expect(payload).not.toContain('"graph"');
    expect(payload).not.toContain("provider_payload");
    expect(payload).not.toContain("example.invalid");
    const preview = parsePresetImport(payload);
    expect(preview.valid).toBe(true);
    expect(preview.items[0]?.name).toBe("Editorial light");
    expect(preview.items[0]?.attachments[0]?.assetId).toBeUndefined();
  });

  it("shows validation errors before import mutation", () => {
    expect(parsePresetImport("{\"schema\":\"unknown\",\"presets\":[]}").valid).toBe(false);
    const invalid = parsePresetImport(JSON.stringify({ schema: "generation-studio-preset/v1", presets: [{ name: "" }] }));
    expect(invalid.errors[0]).toMatch(/name/i);
  });

  it("omits non-portable asset-only attachments and warns before import", () => {
    const payload = serializePresetExport([{
      name: "Asset-only",
      description: "",
      prompt: "soft light",
      imageSettings: {},
      generationSettings: {},
      attachments: [{ assetId: "ast_12345678", role: "reference" }],
      modelId: null,
      modelFamily: null,
      metadata: {},
    }]);
    expect(JSON.parse(payload).presets[0].attachments).toEqual([]);
    const preview = parsePresetImport(payload);
    expect(preview.valid).toBe(true);
    expect(preview.items[0]?.attachments).toEqual([]);

    const importedLegacy = parsePresetImport(JSON.stringify({
      schema: "generation-studio-preset/v1",
      presets: [{ name: "Legacy", attachments: [{ assetId: "ast_12345678" }] }],
    }));
    expect(importedLegacy.valid).toBe(true);
    expect(importedLegacy.items[0]?.attachments).toEqual([]);
    expect(importedLegacy.warnings.join(" ")).toMatch(/without a portable checksum/i);
  });

  it("rejects unsafe preset settings during the import preview", () => {
    const preview = parsePresetImport(JSON.stringify({
      schema: "generation-studio-preset/v1",
      presets: [{ name: "Unsafe", prompt: "https://example.invalid/model.safetensors", generationSettings: {} }],
    }));
    expect(preview.valid).toBe(false);
    expect(preview.errors.join(" ")).toMatch(/secret, URL, or filesystem path/i);
  });
});
