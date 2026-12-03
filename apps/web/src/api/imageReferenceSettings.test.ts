import { describe, expect, it } from "vitest";
import { StudioApiError } from "./client";
import {
  assertCurrentImageReference,
  hasRetiredImageReference,
  IMAGE_REFERENCE_SETTING_IDS,
  isImageReferenceProvenanceSetting,
  mapImageReferencePatchIdentity,
  RETIRED_ANIMA_INPAINT_REFERENCE_ID,
  RETIRED_IMAGE_REFERENCE_REASON,
} from "./imageReferenceSettings";

const identity = {
  patch_id: "anima_kawai_inpaint_lllite",
  sha256: "Ab".repeat(32),
  revision: "Cd".repeat(20),
  filename: "reference-fixture.safetensors",
  byte_size: 1234,
  cond_in_channels: 4,
  inpaint_masked_input: true,
};

describe("画像参照設定の境界", () => {
  it("編集対象は参照設定の5項目だけを列挙する", () => {
    expect(IMAGE_REFERENCE_SETTING_IDS).toEqual(["reference_mode", "reference_role_ref_kv_strength", "reference_patch_id", "reference_strength", "reference_start_percent", "reference_end_percent", "reference_v2_strength", "reference_v2_guidance", "reference_v2_end", "reference_v2_correction", "snapref_mode", "snapref_fidelity", "snapref_strength_1", "snapref_strength_2", "snapref_strength_3", "snapref_strength_4", "snapref_strength_5", "snapref_strength_6", "snapref_strength_7", "snapref_strength_8"]);
  });

  it("廃止IDだけを検出し既存invalid_requestで明示的な再選択を求める", () => {
    const settings = Object.freeze({ reference_patch_id: RETIRED_ANIMA_INPAINT_REFERENCE_ID });
    expect(hasRetiredImageReference(settings)).toBe(true);
    expect(() => assertCurrentImageReference(settings)).toThrowError(StudioApiError);
    expect(() => assertCurrentImageReference(settings)).toThrowError(RETIRED_IMAGE_REFERENCE_REASON);
    try {
      assertCurrentImageReference(settings);
    } catch (error) {
      expect(error).toMatchObject({ status: 422, code: "invalid_request" });
    }
    expect(settings.reference_patch_id).toBe("anima_lllite_inpaint_v2");
  });

  it.each([undefined, null, {}, { reference_patch_id: "anima_kawai_inpaint_lllite" }, { reference_patch_id: "anima_lllite_v1" }])("未指定または現行IDを別のIDへ書き換えない: %j", (settings) => {
    expect(hasRetiredImageReference(settings)).toBe(false);
    expect(() => assertCurrentImageReference(settings)).not.toThrow();
  });

  it.each(["reference_patch_identity", "referencePatchIdentity", "reference_patch_sha256", "referencePatchSha256", "reference_patch_revision", "referencePatchRevision", "reference_patch_identity_claim", "ReferencePatchSha256Claim", "referencePatchRevisionHint"])("予約済みの由来情報と派生claimを検出する: %s", (key) => {
    expect(isImageReferenceProvenanceSetting(key)).toBe(true);
  });

  it.each(IMAGE_REFERENCE_SETTING_IDS)("通常の参照設定を予約項目として扱わない: %s", (key) => {
    expect(isImageReferenceProvenanceSetting(key)).toBe(false);
  });

  it("snake/camelの由来情報をallowlistへ投影し値を補完・小文字化しない", () => {
    const raw = Object.freeze({ ...identity, raw_path: "private", token: "discard" });
    const mapped = mapImageReferencePatchIdentity(raw, identity.patch_id);
    expect(mapped).toEqual({ patchId: identity.patch_id, sha256: identity.sha256, revision: identity.revision, filename: identity.filename, byteSize: identity.byte_size, condInChannels: 4, inpaintMaskedInput: true });
    expect(mapped).not.toBe(raw);
    expect(mapImageReferencePatchIdentity(mapped, identity.patch_id)).toEqual(mapped);
    expect(raw).toHaveProperty("raw_path", "private");
  });

  it.each([undefined, null, [], "identity", {}, { patch_id: identity.patch_id }])("不在または不完全なidentityを補完しない: %j", (value) => {
    expect(mapImageReferencePatchIdentity(value)).toBeUndefined();
  });

  it.each([
    ["patch_id", "../patch"], ["patch_id", "a".repeat(161)],
    ["sha256", "a".repeat(63)], ["sha256", "g".repeat(64)],
    ["revision", "b".repeat(39)], ["revision", "g".repeat(40)],
    ["filename", "../adapter.safetensors"], ["filename", "C:\\adapter.safetensors"], ["filename", "adapter.bin"],
    ["byte_size", 0], ["byte_size", -1], ["byte_size", 1.5], ["byte_size", Number.MAX_SAFE_INTEGER + 1], ["byte_size", "1234"],
    ["cond_in_channels", 3], ["cond_in_channels", "4"],
    ["inpaint_masked_input", false], ["inpaint_masked_input", "true"],
  ])("不正なidentityを拒否する: %s=%s", (key, value) => {
    expect(mapImageReferencePatchIdentity({ ...identity, [key as string]: value })).toBeUndefined();
  });

  it("snapshotと異なるpatch IDを拒否し旧IDのidentityも改名しない", () => {
    expect(mapImageReferencePatchIdentity(identity, "anima_lllite_v1")).toBeUndefined();
    expect(mapImageReferencePatchIdentity({ ...identity, patch_id: RETIRED_ANIMA_INPAINT_REFERENCE_ID }, RETIRED_ANIMA_INPAINT_REFERENCE_ID)?.patchId).toBe(RETIRED_ANIMA_INPAINT_REFERENCE_ID);
  });
});
