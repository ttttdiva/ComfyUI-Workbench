import { describe, expect, it } from "vitest";
import { h3ProfileMatches, h3ProfileSelection, legacyH3UpscaleActive, pikaModelMatches, uniqueH3Variant } from "./h3ProfileSelection";
import type { VideoProfile } from "./api/videoTypes";

const profile = (changes: Partial<VideoProfile> = {}): VideoProfile => ({ value: "one", label: "H3", enabled: true, verification: "verified", nativeH3: true, stages: [], ...changes });

describe("H3 profile selection", () => {
  it("keeps legacy profiles as regular H3", () => {
    expect(h3ProfileSelection(profile())).toEqual({ method: "h3", hires: false, videoVae: "official" });
  });
  it("rejects a combined method and Relay option", () => {
    const item = profile({ generationMethod: "pika_h3_flex", relayHires: true });
    expect(h3ProfileMatches(item, { method: "pika_h3_flex", hires: true })).toBe(false);
    expect(h3ProfileMatches(item, { method: "h3_fast_tail", hires: true })).toBe(false);
    expect(h3ProfileMatches(item, { method: "pika_h3_flex", hires: false })).toBe(false);
  });
  it("rejects unknown method metadata", () => {
    expect(h3ProfileMatches(profile({ generationMethod: "unsupported" }), { method: "unsupported", hires: false })).toBe(false);
  });
  it("accepts Turbo only for T2VA or I2VA without Relay", () => {
    for (const mode of ["T2VA", "I2VA"]) {
      expect(h3ProfileMatches(profile({ mode, generationMethod: "h3_turbo" }), { method: "h3_turbo", hires: false })).toBe(true);
    }
    expect(h3ProfileMatches(profile({ mode: "V2V", generationMethod: "h3_turbo" }), { method: "h3_turbo", hires: false })).toBe(false);
    expect(h3ProfileMatches(profile({ mode: "T2VA", generationMethod: "h3_turbo", relayHires: true }), { method: "h3_turbo", hires: true })).toBe(false);
  });
  it("requires one matching server model for Pika without changing legacy H3", () => {
    const pika = profile({ generationMethod: "pika_h3_flex", modelId: "m1", generationModelIds: ["m1"] });
    expect(pikaModelMatches(pika, "m1")).toBe(true);
    expect(pikaModelMatches(pika, "m2")).toBe(false);
    expect(pikaModelMatches({ ...pika, generationModelIds: ["m1", "m1"] }, "m1")).toBe(false);
    expect(pikaModelMatches({ ...pika, generationModelIds: ["m1", "m2"] }, "m1")).toBe(false);
    expect(pikaModelMatches({ ...pika, generationModelIds: undefined }, "m1")).toBe(false);
    expect(pikaModelMatches(profile(), "legacy")).toBe(true);
  });
  it("auto-selects only a unique verified member with the same group, mode, roles and model", () => {
    const current = profile({ value: "base", variantGroup: "h3.t2v", mode: "T2VA", inputRoles: [], generationModelIds: ["m1"] });
    const target = profile({ ...current, value: "relay", relayHires: true });
    const requested = { method: "h3" as const, hires: true };
    expect(uniqueH3Variant(current, [current, target], requested)?.value).toBe("relay");
    // A later catalog refresh is evaluated afresh; stale or removed members do not remain eligible.
    expect(uniqueH3Variant(current, [current], requested)).toBeUndefined();
    expect(uniqueH3Variant(current, [current, { ...target, enabled: false }], requested)).toBeUndefined();
    expect(uniqueH3Variant(current, [current, target, { ...target, value: "duplicate" }], requested)).toBeUndefined();
    for (const wrong of [
      { ...target, variantGroup: "other" }, { ...target, mode: "I2VA" },
      { ...target, generationModelIds: ["other"] }, { ...target, inputRoles: undefined },
      { ...target, requiredBindingRoles: ["first_frame"] },
      { ...target, enabled: false }, { ...target, verification: "unverified" as const },
      { ...target, generationMethod: "unsupported" as const },
    ]) expect(uniqueH3Variant(current, [wrong], requested)).toBeUndefined();
    expect(uniqueH3Variant({ ...current, enabled: false }, [target], requested)).toBeUndefined();
    expect(uniqueH3Variant({ ...current, variantGroup: undefined }, [target], requested)).toBeUndefined();
    expect(uniqueH3Variant({ ...current, variantGroup: "../invalid" }, [target], requested)).toBeUndefined();
    expect(uniqueH3Variant(current, [target], { method: "unsupported", hires: true })).toBeUndefined();
  });
  it("switches the VAE only to a unique verified compatible variant", () => {
    const current = profile({ variantGroup: "family", mode: "T2VA", inputRoles: [], generationModelIds: ["m1"] });
    const target = profile({ ...current, value: "seamless", videoVaeId: "seamless_anime" });
    const requested = { method: "h3" as const, hires: false, videoVae: "seamless_anime" as const };
    expect(uniqueH3Variant(current, [current, target], requested)?.value).toBe("seamless");
    expect(uniqueH3Variant(current, [target, { ...target, value: "duplicate" }], requested)).toBeUndefined();
    expect(uniqueH3Variant(current, [{ ...target, enabled: false }], requested)).toBeUndefined();
    expect(uniqueH3Variant(current, [{ ...target, videoVaeId: "unsupported" }], requested)).toBeUndefined();
    expect(h3ProfileMatches(profile({ videoVaeId: "unsupported" }), { method: "h3", hires: false })).toBe(false);
  });
  it("does not auto-select a Pika profile with ambiguous fixed model metadata", () => {
    const current = profile({ value: "base", variantGroup: "family", mode: "T2VA", inputRoles: [], modelId: "m1", generationModelIds: ["m1", "m2"] });
    const pika = profile({ ...current, value: "pika", generationMethod: "pika_h3_flex" });
    expect(uniqueH3Variant(current, [pika], { method: "pika_h3_flex", hires: false })).toBeUndefined();
  });
  it("blocks either saved legacy upscale layout without discarding the data", () => {
    expect(legacyH3UpscaleActive(undefined)).toBe(false);
    expect(legacyH3UpscaleActive({ h3_upscale: { enabled: false } })).toBe(false);
    expect(legacyH3UpscaleActive({ h3_upscale: { enabled: false }, workflow_controls: { h3_upscale: { enabled: true } } })).toBe(true);
    expect(legacyH3UpscaleActive({ h3_upscale: { enabled: true } })).toBe(true);
    expect(legacyH3UpscaleActive({ h3_upscale: null })).toBe(true);
  });
  it("does not auto-switch between a certified canvas and missing canvas metadata", () => {
    const canvas = { width: 960, height: 544, frameCount: 124, fps: 24, finalWidth: 960, finalHeight: 544 };
    const current = profile({ value: "base", variantGroup: "family", mode: "T2VA", inputRoles: [], modelId: "m1", generationModelIds: ["m1"], verifiedCanvas: canvas });
    const target = profile({ ...current, value: "relay", relayHires: true, verifiedCanvas: undefined });
    expect(uniqueH3Variant(current, [target], { method: "h3", hires: true })).toBeUndefined();
  });
});
