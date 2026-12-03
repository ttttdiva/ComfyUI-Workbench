/** Generic Preset transport/UI contracts.  Presets hold semantic settings and
 * opaque Asset/OutputVersion references; they never contain CAS bytes or raw
 * ComfyUI graphs. */

export interface PresetAttachment {
  assetId?: string | null;
  outputVersionId?: string | null;
  checksum?: string | null;
  role?: string | null;
  label?: string | null;
  kind?: string | null;
  weight?: number | null;
}

export interface PresetRevision {
  presetId: string;
  revisionId: string;
  revision: number;
  workspaceId: string;
  projectId: string;
  ownerPrincipalId: string;
  name: string;
  description: string;
  prompt: unknown;
  imageSettings: Record<string, unknown>;
  generationSettings: Record<string, unknown>;
  attachments: PresetAttachment[];
  modelId?: string | null;
  modelFamily?: string | null;
  metadata: Record<string, unknown>;
  checksum: string;
  createdAt: string;
}

export type PresetInput = Omit<PresetRevision, "presetId" | "revisionId" | "revision" | "workspaceId" | "projectId" | "ownerPrincipalId" | "checksum" | "createdAt">;

export type PresetPatch = Partial<{
  name: string;
  description: string;
  prompt: unknown;
  imageSettings: Record<string, unknown> | null;
  generationSettings: Record<string, unknown> | null;
  attachments: PresetAttachment[] | null | { add?: PresetAttachment[]; remove?: string[] };
  modelId: string | null;
  modelFamily: string | null;
  metadata: Record<string, unknown> | null;
}>;

export interface PresetStack {
  presetIds: string[];
  localOverride?: Partial<PresetInput> & Record<string, unknown>;
}

/**
 * Browser-safe, versioned interchange format for generation presets.
 *
 * Scope/owner/revision identities are deliberately not part of an export.
 * They are server-owned and are re-issued when an item is imported into a
 * workspace.  Asset references may be retained only when the caller opts in
 * to an in-scope export; the adapter still strips workspace metadata.
 */
export const PRESET_EXPORT_SCHEMA = "generation-studio-preset/v1" as const;
export interface PresetExportItem {
  name: string;
  description?: string;
  prompt: unknown;
  imageSettings: Record<string, unknown>;
  generationSettings: Record<string, unknown>;
  attachments: PresetAttachment[];
  modelId?: string | null;
  modelFamily?: string | null;
  metadata?: Record<string, unknown>;
}

export interface PresetExportEnvelope {
  schema: typeof PRESET_EXPORT_SCHEMA;
  exportedAt?: string;
  presets: PresetExportItem[];
}

export interface PresetImportPreview {
  valid: boolean;
  items: PresetExportItem[];
  errors: string[];
  warnings: string[];
}

export interface ResolvedPreset {
  prompt: unknown;
  imageSettings: Record<string, unknown>;
  generationSettings: Record<string, unknown>;
  attachments: PresetAttachment[];
  modelId?: string | null;
  modelFamily?: string | null;
  metadata: Record<string, unknown>;
  layers: string[];
  checksum: string;
}

export interface PresetList {
  items: PresetRevision[];
  total: number;
}

export interface PresetApiClient {
  list(): Promise<PresetList>;
  create(input: PresetInput): Promise<PresetRevision>;
  get(presetId: string): Promise<PresetRevision>;
  /** Fetch one immutable revision without substituting the current revision. */
  getRevision?(presetId: string, revision: number): Promise<PresetRevision>;
  patch(presetId: string, patch: PresetPatch, expectedRevision?: number): Promise<PresetRevision>;
  remove(presetId: string): Promise<{ presetId: string; deleted: boolean; revision: number }>;
  resolve(stack: PresetStack): Promise<ResolvedPreset>;
}
