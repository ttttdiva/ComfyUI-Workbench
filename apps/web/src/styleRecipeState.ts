/** 編集で既存の不変Revision/Asset pinを暗黙に最新へ更新しない。 */
import type { LibraryAsset } from "./api/coreTypes";
import type { PresetRevision } from "./api/presetTypes";
import type { StyleBinding, StyleReferenceBinding } from "./api/styleComparisonTypes";

type PresetPin = NonNullable<StyleBinding["preset"]>;
type AvailablePreset = Pick<PresetRevision, "presetId" | "revision" | "checksum">;

export function stylePresetKey(pin: PresetPin): string {
  return `${pin.preset_id}:${pin.revision}`;
}

export function resolveStylePreset(current: StyleBinding["preset"], key: string, presets: readonly AvailablePreset[]): PresetPin | null {
  if (!key) return null;
  if (current && stylePresetKey(current) === key) return { ...current };
  const selected = presets.find((p) => `${p.presetId}:${p.revision}` === key);
  if (!selected) throw new Error("指定Preset Revisionを取得できません。選び直してください。");
  return { preset_id: selected.presetId, revision: selected.revision, checksum: selected.checksum };
}

export function resolveStyleReference(current: StyleReferenceBinding | undefined, id: string, assets: readonly Pick<LibraryAsset, "assetId" | "checksum" | "state" | "mimeType">[], controls: Pick<StyleReferenceBinding, "role" | "strength" | "information_extracted">): StyleReferenceBinding[] {
  if (!id) return [];
  if (current?.asset_id === id) return [{ ...current, ...controls }];
  const asset = assets.find((a) => a.assetId === id && a.state === "ready" && a.mimeType.startsWith("image/"));
  if (!asset) throw new Error("参照画像を取得できません。選び直してください。");
  return [{ asset_id: asset.assetId, checksum: asset.checksum, ...controls }];
}
