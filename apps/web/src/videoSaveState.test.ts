import { describe, expect, it } from "vitest";
import { canonicalVideoSaveSnapshot, sameVideoSaveSnapshot } from "./videoSaveState";

describe("Video save snapshot canonicalization", () => {
  it("treats server omitted optional nulls and JSON object key order as equal", () => {
    const client = {
      settings: {
        workflow: "workflow.video.general",
        h3_loras: [
          { adapter_id: "wad_a", strength: 0.1 },
          { adapter_id: "wad_b", strength: 0.2 },
        ],
        h3_lora: null,
        channels: null,
        sampleRateHz: null,
        posterTimestampMs: null,
        posterAssetId: undefined,
      },
      references: [{ source_type: "asset", reference_id: "ast_a", checksum: "a", role: "first_frame" }],
    };
    const server = {
      references: [{ role: "first_frame", checksum: "a", reference_id: "ast_a", source_type: "asset" }],
      settings: {
        h3_loras: [
          { strength: 0.1, adapter_id: "wad_a" },
          { strength: 0.2, adapter_id: "wad_b" },
        ],
        workflow: "workflow.video.general",
      },
    };

    expect(sameVideoSaveSnapshot(client, server)).toBe(true);
    expect(client.settings).toHaveProperty("h3_lora", null);
    expect(client.settings).toHaveProperty("posterAssetId", undefined);
  });

  it("keeps scalar values, LoRA strength, reference identity, and array order semantic", () => {
    const base = {
      settings: { enabled: false, seed: 0, label: "", h3_loras: [{ adapter_id: "wad_a", strength: 0.1 }, { adapter_id: "wad_b", strength: 0.2 }] },
      references: [{ source_type: "asset", reference_id: "ast_a", checksum: "a", role: "first_frame" }, { source_type: "asset", reference_id: "ast_b", checksum: "b", role: "last_frame" }],
    };
    expect(sameVideoSaveSnapshot(base, { settings: { ...base.settings, enabled: true }, references: base.references })).toBe(false);
    expect(sameVideoSaveSnapshot(base, { settings: { ...base.settings, seed: 1 }, references: base.references })).toBe(false);
    expect(sameVideoSaveSnapshot(base, { settings: { ...base.settings, label: "x" }, references: base.references })).toBe(false);
    expect(sameVideoSaveSnapshot(base, { settings: { ...base.settings, h3_loras: [{ adapter_id: "wad_a", strength: 0.15 }, { adapter_id: "wad_b", strength: 0.2 }] }, references: base.references })).toBe(false);
    expect(sameVideoSaveSnapshot(base, { settings: base.settings, references: [...base.references].reverse() })).toBe(false);
    expect(sameVideoSaveSnapshot({ settings: { seed: null } }, { settings: {} })).toBe(false);
    expect(sameVideoSaveSnapshot({ settings: { seed: 42 } }, { settings: { seed: null } })).toBe(false);
    expect(sameVideoSaveSnapshot({ settings: { seed: null } }, { settings: { seed: null } })).toBe(true);
    expect(sameVideoSaveSnapshot({ settings: { stageValues: { "motion.seed": null } } }, { settings: { stageValues: {} } })).toBe(false);
    expect(sameVideoSaveSnapshot({ settings: { stageValues: { channels: null } } }, { settings: { stageValues: {} } })).toBe(false);
    expect(sameVideoSaveSnapshot({ references: [{ channels: null }] }, { references: [{}] })).toBe(false);
    const form = { settings: { provider: "llp_fake_video_00000001", generation_model: "model.video.simulation" } };
    const projected = { settings: { ...form.settings, provider_id: "llp_fake_video_00000001", model_id: "lmd_fake_video_00000001", external_egress_approved: false } };
    expect(sameVideoSaveSnapshot(form, projected)).toBe(true);
    expect(sameVideoSaveSnapshot(form, { settings: { ...projected.settings, provider: "llp_other" } })).toBe(false);
    expect(sameVideoSaveSnapshot(form, { settings: { ...projected.settings, generation_model: "model.other" } })).toBe(false);
  });

  it("canonicalizes nested maps without mutating the form snapshot", () => {
    const snapshot = {
      settings: { nested: { z: 1, optional: null, a: 2 }, list: [0, false, "", null] },
      references: [],
    };
    const before = structuredClone(snapshot);
    expect(canonicalVideoSaveSnapshot(snapshot)).toBe(JSON.stringify({ references: [], settings: { list: [0, false, "", null], nested: { a: 2, optional: null, z: 1 } } }));
    expect(snapshot).toEqual(before);
  });
});
