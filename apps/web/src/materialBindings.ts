export interface MaterialBinding {
  handle: string;
  component_id: string;
  component_revision_id: string;
  checksum: string;
}

export function readSavedMaterialBindings(value: unknown): MaterialBinding[] {
  if (!Array.isArray(value)) return [];
  return value.slice(0, 8).filter((item): item is MaterialBinding => {
    if (!item || typeof item !== "object") return false;
    const binding = item as Record<string, unknown>;
    return typeof binding.handle === "string" && typeof binding.component_id === "string"
      && typeof binding.component_revision_id === "string" && typeof binding.checksum === "string";
  }).map(({ handle, component_id, component_revision_id, checksum }) => ({ handle, component_id, component_revision_id, checksum }));
}
