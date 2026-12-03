import { describe, expect, it } from "vitest";
import { mossCaptionSidecarBaseName, parseMossCaptionSidecar, serializeMossCaptionSdScripts } from "./MossCaptionSidecar";

const checksum = "a".repeat(64);
const sidecar = {
  schema: "generation-studio.moss-image-caption",
  schemaVersion: 1,
  source: { sha256: checksum },
  model: { profileId: "server_caption_profile", modelRevision: "model-revision-2" },
  promptRevision: "prompt-revision-4",
  captions: { long: "Long caption, first line.\nSecond line stays.", medium: "Medium caption.", short: "Short caption." },
};

describe("MOSS caption sidecars", () => {
  it("requires the caption-only schema and selected source checksum", () => {
    expect(parseMossCaptionSidecar(JSON.stringify(sidecar), checksum)).toMatchObject({ valid: true, sidecar });
    expect(parseMossCaptionSidecar(JSON.stringify(sidecar), "b".repeat(64))).toMatchObject({ valid: false, error: "The sidecar checksum does not match the selected image." });
    expect(parseMossCaptionSidecar(JSON.stringify({ schema: "layout-json/v1", layout: {} }), checksum)).toMatchObject({ valid: false });
  });

  it("keeps candidate newlines and uses comment-labelled sd-scripts boundaries", () => {
    const parsed = parseMossCaptionSidecar(JSON.stringify(sidecar), checksum);
    if (parsed.valid === false) throw new Error(parsed.error);
    const output = serializeMossCaptionSdScripts(parsed.sidecar.captions);
    expect(output.startsWith("---===--- # long\nLong caption, first line.\nSecond line stays.\n")).toBe(true);
    expect(output).toContain("---===--- # medium\nMedium caption.");
    expect(output).toContain("---===--- # short\nShort caption.");
  });

  it("rejects control characters in pinned ids while accepting a normal space", () => {
    for (const codePoint of [0x00, 0x1f, 0x7f]) {
      const invalid = { ...sidecar, model: { ...sidecar.model, profileId: `profile${String.fromCharCode(codePoint)}id` } };
      expect(parseMossCaptionSidecar(JSON.stringify(invalid), checksum)).toMatchObject({ valid: false, error: "The sidecar does not include its pinned profile revision." });
    }
    const withSpace = { ...sidecar, model: { ...sidecar.model, profileId: `profile${String.fromCharCode(0x20)}id` } };
    expect(parseMossCaptionSidecar(JSON.stringify(withSpace), checksum)).toMatchObject({ valid: true });
  });

  it("adds a checksum suffix so same-stem caption files stay distinct", () => {
    expect(mossCaptionSidecarBaseName("portrait.png", checksum)).toBe(`portrait--${checksum.slice(0, 8)}`);
    expect(mossCaptionSidecarBaseName("portrait.png", "b".repeat(64))).not.toBe(mossCaptionSidecarBaseName("portrait.jpg", checksum));
    for (const codePoint of [0x00, 0x1f]) {
      expect(mossCaptionSidecarBaseName(`name${String.fromCharCode(codePoint)}part.png`, checksum)).toBe(mossCaptionSidecarBaseName("name?part.png", checksum));
    }
    expect(mossCaptionSidecarBaseName(`name${String.fromCharCode(0x7f)}part.png`, checksum)).not.toBe(mossCaptionSidecarBaseName("name?part.png", checksum));
  });
});
