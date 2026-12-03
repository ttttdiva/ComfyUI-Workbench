import { describe, expect, it } from "vitest";
import { materialRevisionPayload } from "./MaterialEditor";

describe("materialRevisionPayload", () => {
  it("画像 pin と由来を revision に含める", () => {
    const reference = { assetId: "ast_test", checksum: "a".repeat(64), role: "primary" as const };
    expect(materialRevisionPayload(undefined, { label: "  Alice  ", tags: "blue hair", naturalText: "A person", negative: "blur", references: [reference], provenance: { tagger: { model_id: "test" } } })).toMatchObject({ label: "Alice", templateSource: "blue hair", defaultCategory: "positive", naturalText: "A person", negativeTemplateSource: "blur", referenceAssets: [reference], provenance: { tagger: { model_id: "test" } } });
  });
});
