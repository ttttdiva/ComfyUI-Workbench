import { StudioApiError } from "./client";
import type { AuthTransport } from "./auth";
import {
  PRESET_EXPORT_SCHEMA,
} from "./presetTypes";
import type {
  PresetApiClient,
  PresetAttachment,
  PresetExportEnvelope,
  PresetExportItem,
  PresetInput,
  PresetImportPreview,
  PresetList,
  PresetPatch,
  PresetRevision,
  PresetStack,
  ResolvedPreset,
} from "./presetTypes";

type Json = Record<string, unknown>;
export interface PresetApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

const record = (value: unknown): Json => value && typeof value === "object" && !Array.isArray(value) ? value as Json : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const stringValue = (value: unknown, fallback = ""): string => typeof value === "string" ? value : fallback;
const nullableString = (value: unknown): string | null => typeof value === "string" ? value : null;
const numberValue = (value: unknown, fallback = 0): number => typeof value === "number" && Number.isFinite(value) ? value : fallback;

const EXPORT_MAX_BYTES = 512 * 1024;
const UNSAFE_EXPORT_KEY = /(?:owner|workspace|project|principal|token|secret|credential|password|session|cookie|(?:^|[_-])(?:provider(?:[_-]?(?:payload|request|response|config))?|raw|graph|workflow|checkpoint|ckpt|filesystem|runtime|executable|command|endpoint|url|host|path)(?:$|[_-]))/i;
const UNSAFE_EXPORT_VALUE = /(?:https?:\/\/|file:\/\/|(?:^|\s)(?:bearer\s+|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=])|(?:^|\s)(?:[A-Za-z]:[\\/]|\.\.?[\\/])|(?:^|\s)[^\s,]+[\\/][^\s,]+\.(?:safetensors|ckpt|pt|pth|bin|json|ya?ml|png|jpe?g|webp)(?:$|\s))/iu;
const stripControlCharacters = (value: string): string => Array.from(value).filter((character) => { const code = character.charCodeAt(0); return code >= 32 && code !== 127; }).join("");
const hasControlCharacters = (value: string): boolean => Array.from(value).some((character) => { const code = character.charCodeAt(0); return code < 32 || code === 127; });
function hasUnsafeExportContent(value: unknown, key = ""): boolean {
  if (UNSAFE_EXPORT_KEY.test(key)) return true;
  if (typeof value === "string") return hasControlCharacters(value) || UNSAFE_EXPORT_VALUE.test(value);
  if (Array.isArray(value)) return value.some((item) => hasUnsafeExportContent(item));
  if (value && typeof value === "object") return Object.entries(value as Record<string, unknown>).some(([childKey, child]) => hasUnsafeExportContent(child, childKey));
  return false;
}

function presetImportValueError(value: unknown, field: string, depth = 0): string | undefined {
  if (depth > 12) return `${field} is too deeply nested.`;
  if (value === null || typeof value === "boolean") return undefined;
  if (typeof value === "number") return Number.isFinite(value) ? undefined : `${field} contains a non-finite number.`;
  if (typeof value === "string") return hasUnsafeExportContent(value) ? `${field} contains a secret, URL, or filesystem path.` : undefined;
  if (Array.isArray(value)) {
    if (value.length > 256) return `${field} has too many values.`;
    for (let index = 0; index < value.length; index += 1) {
      const error = presetImportValueError(value[index], `${field}[${index}]`, depth + 1);
      if (error) return error;
    }
    return undefined;
  }
  if (value && typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length > 128) return `${field} has too many keys.`;
    for (const [key, child] of entries) {
      if (!/^[A-Za-z][A-Za-z0-9_.:-]{0,95}$/u.test(key)) return `${field} has an invalid key.`;
      if (UNSAFE_EXPORT_KEY.test(key)) return `${field}.${key} is not portable semantic data.`;
      const error = presetImportValueError(child, `${field}.${key}`, depth + 1);
      if (error) return error;
    }
  }
  return undefined;
}

/** Remove server/runtime-owned values before an interchange payload leaves the browser. */
function sanitizeExportValue(value: unknown, key = ""): unknown {
  if (UNSAFE_EXPORT_KEY.test(key)) return undefined;
  if (typeof value === "string") {
    const cleaned = stripControlCharacters(value);
    return UNSAFE_EXPORT_VALUE.test(cleaned) ? undefined : cleaned;
  }
  if (Array.isArray(value)) return value.map((item) => sanitizeExportValue(item)).filter((item) => item !== undefined);
  if (value && typeof value === "object") {
    return Object.fromEntries(Object.entries(value as Record<string, unknown>).flatMap(([entryKey, entryValue]) => {
      const next = sanitizeExportValue(entryValue, entryKey);
      return next === undefined ? [] : [[entryKey, next]];
    }));
  }
  return value;
}

function exportAttachment(value: PresetAttachment): PresetAttachment | undefined {
  // Asset/output IDs are scoped server identities.  Checksums and labels are
  // enough for a human preview while avoiding cross-workspace identity leaks.
  // An asset-only reference has no portable identity after those IDs are
  // stripped.  Do not emit an all-null attachment object that the server will
  // reject on re-import; the import preview reports the omission instead.
  if (!value.checksum || [value.role, value.label, value.kind].some((item) => typeof item === "string" && hasUnsafeExportContent(item))) return undefined;
  return {
    checksum: value.checksum,
    role: value.role ?? null,
    label: value.label ?? null,
    kind: value.kind ?? null,
    weight: value.weight ?? null,
  };
}

export function toPresetExportItem(value: PresetRevision | PresetInput): PresetExportItem {
  return {
    name: stringValue(value.name).trim(),
    description: stringValue(value.description).trim() || undefined,
    prompt: sanitizeExportValue(value.prompt ?? ""),
    imageSettings: (sanitizeExportValue(value.imageSettings ?? {}) ?? {}) as Record<string, unknown>,
    generationSettings: (sanitizeExportValue(value.generationSettings ?? {}) ?? {}) as Record<string, unknown>,
    attachments: array(value.attachments).map((item) => exportAttachment(mapAttachment(item))).filter((item): item is PresetAttachment => Boolean(item)),
    modelId: value.modelId ?? null,
    modelFamily: value.modelFamily ?? null,
    metadata: (sanitizeExportValue(value.metadata ?? {}) ?? {}) as Record<string, unknown>,
  };
}

export function createPresetExport(presets: readonly (PresetRevision | PresetInput)[], exportedAt = new Date().toISOString()): PresetExportEnvelope {
  return { schema: PRESET_EXPORT_SCHEMA, exportedAt, presets: presets.map(toPresetExportItem) };
}

export function serializePresetExport(presets: readonly (PresetRevision | PresetInput)[]): string {
  return JSON.stringify(createPresetExport(presets), null, 2);
}

function normalizeImportItem(value: unknown, index: number): { item?: PresetExportItem; error?: string; warning?: string } {
  const raw = record(value);
  const name = stringValue(raw.name).trim();
  if (!name) return { error: `Preset ${index + 1} needs a name.` };
  if (name.length > 160) return { error: `Preset ${index + 1} name is too long.` };
  if (hasControlCharacters(name)) return { error: `Preset ${index + 1} name contains control characters.` };
  const description = stringValue(raw.description).trim();
  if (description.length > 500) return { error: `Preset ${index + 1} description is too long.` };
  const imageSettings = record(raw.imageSettings ?? raw.image_settings);
  const generationSettings = record(raw.generationSettings ?? raw.generation_settings);
  const rawAttachments = array(raw.attachments);
  const attachments = rawAttachments.map(mapAttachment).map(exportAttachment).filter((item): item is PresetAttachment => Boolean(item));
  const omittedAttachments = rawAttachments.length - attachments.length;
  const item: PresetExportItem = {
    name,
    ...(description ? { description } : {}),
    prompt: sanitizeExportValue(raw.prompt ?? ""),
    imageSettings: (sanitizeExportValue(imageSettings) ?? {}) as Record<string, unknown>,
    generationSettings: (sanitizeExportValue(generationSettings) ?? {}) as Record<string, unknown>,
    attachments,
    modelId: nullableString(raw.modelId ?? raw.model_id),
    modelFamily: nullableString(raw.modelFamily ?? raw.model_family),
    metadata: (sanitizeExportValue(record(raw.metadata)) ?? {}) as Record<string, unknown>,
  };
  for (const [field, value] of [
    ["prompt", raw.prompt],
    ["image_settings", raw.imageSettings ?? raw.image_settings],
    ["generation_settings", raw.generationSettings ?? raw.generation_settings],
    ["metadata", raw.metadata],
    ["description", description],
    ["model_id", raw.modelId ?? raw.model_id],
    ["model_family", raw.modelFamily ?? raw.model_family],
  ] as const) {
    const error = presetImportValueError(value, field);
    if (error) return { error: `${name}: ${error}` };
  }
  if (hasUnsafeExportContent(raw.prompt, "prompt") || hasUnsafeExportContent(raw.imageSettings ?? raw.image_settings, "image_settings") || hasUnsafeExportContent(raw.generationSettings ?? raw.generation_settings, "generation_settings") || hasUnsafeExportContent(raw.metadata, "metadata") || hasUnsafeExportContent(description, "description") || hasUnsafeExportContent(raw.modelId ?? raw.model_id, "model_id") || hasUnsafeExportContent(raw.modelFamily ?? raw.model_family, "model_family")) {
    return { error: `${name}: prompt/settings contain a secret, URL, or filesystem path.` };
  }
  const strippedIdentity = ["presetId", "preset_id", "revisionId", "revision_id", "workspaceId", "workspace_id", "projectId", "project_id", "ownerPrincipalId", "owner_principal_id"].some((key) => key in raw);
  const warnings = [
    ...(strippedIdentity ? [`${name}: server-owned identity fields were ignored.`] : []),
    ...(omittedAttachments ? [`${name}: ${omittedAttachments} attachment${omittedAttachments === 1 ? "" : "s"} without a portable checksum were omitted.`] : []),
  ];
  return { item, ...(warnings.length ? { warning: warnings.join(" ") } : {}) };
}

/** Parse and validate an import without mutating server state. */
export function parsePresetImport(input: string | unknown, maxBytes = EXPORT_MAX_BYTES): PresetImportPreview {
  const errors: string[] = [];
  const warnings: string[] = [];
  if (typeof input === "string") {
    const bytes = typeof TextEncoder === "undefined" ? input.length * 2 : new TextEncoder().encode(input).byteLength;
    if (bytes > maxBytes) return { valid: false, items: [], errors: [`Import is too large (maximum ${Math.floor(maxBytes / 1024)} KiB).`], warnings: [] };
  }
  let parsed: unknown;
  try { parsed = typeof input === "string" ? JSON.parse(input) : input; } catch { return { valid: false, items: [], errors: ["Import must be valid JSON."], warnings: [] }; }
  const root = record(parsed);
  if (root.schema !== PRESET_EXPORT_SCHEMA) {
    errors.push(`Unsupported preset schema. Expected ${PRESET_EXPORT_SCHEMA}.`);
    return { valid: false, items: [], errors, warnings };
  }
  const values = array(root.presets);
  if (!values.length) errors.push("Import does not contain any presets.");
  const items: PresetExportItem[] = [];
  const seenNames = new Set<string>();
  values.forEach((value, index) => {
    const result = normalizeImportItem(value, index);
    if (result.item) {
      const nameKey = result.item.name.toLocaleLowerCase();
      if (seenNames.has(nameKey)) errors.push(`${result.item.name}: duplicate preset name in this import.`);
      seenNames.add(nameKey);
      items.push(result.item);
    }
    if (result.error) errors.push(result.error);
    if (result.warning) warnings.push(result.warning);
  });
  return { valid: errors.length === 0, items, errors, warnings };
}

export function presetInputFromExport(item: PresetExportItem): PresetInput {
  return {
    name: item.name,
    description: item.description ?? "",
    prompt: item.prompt,
    imageSettings: { ...item.imageSettings },
    generationSettings: { ...item.generationSettings },
    attachments: item.attachments.map((attachment) => ({ ...attachment })),
    modelId: item.modelId ?? null,
    modelFamily: item.modelFamily ?? null,
    metadata: { ...(item.metadata ?? {}) },
  };
}

function mapAttachment(value: unknown): PresetAttachment {
  const raw = record(value);
  return {
    assetId: nullableString(raw.asset_id ?? raw.assetId),
    outputVersionId: nullableString(raw.output_version_id ?? raw.outputVersionId),
    checksum: nullableString(raw.checksum),
    role: nullableString(raw.role),
    label: nullableString(raw.label),
    kind: nullableString(raw.kind),
    weight: typeof raw.weight === "number" && Number.isFinite(raw.weight) ? raw.weight : null,
  };
}

function mapWireAttachment(value: unknown): PresetAttachment {
  const raw = record(value);
  return {
    assetId: nullableString(raw.asset_id),
    outputVersionId: nullableString(raw.output_version_id),
    checksum: nullableString(raw.checksum),
    role: nullableString(raw.role),
    label: nullableString(raw.label),
    kind: nullableString(raw.kind),
    weight: typeof raw.weight === "number" && Number.isFinite(raw.weight) ? raw.weight : null,
  };
}

function mapRevision(value: unknown): PresetRevision {
  const raw = record(value);
  return {
    presetId: stringValue(raw.preset_id),
    revisionId: stringValue(raw.revision_id),
    revision: numberValue(raw.revision),
    workspaceId: stringValue(raw.workspace_id),
    projectId: stringValue(raw.project_id),
    ownerPrincipalId: stringValue(raw.owner_principal_id),
    name: stringValue(raw.name),
    description: stringValue(raw.description),
    prompt: raw.prompt ?? "",
    imageSettings: record(raw.image_settings),
    generationSettings: record(raw.generation_settings),
    attachments: array(raw.attachments).map(mapWireAttachment),
    modelId: nullableString(raw.model_id),
    modelFamily: nullableString(raw.model_family),
    metadata: record(raw.metadata),
    checksum: stringValue(raw.checksum),
    createdAt: stringValue(raw.created_at, new Date().toISOString()),
  };
}

function mapList(value: unknown): PresetList {
  const raw = record(value);
  return { items: array(raw.items).map(mapRevision), total: numberValue(raw.total, array(raw.items).length) };
}

function mapResolved(value: unknown): ResolvedPreset {
  const raw = record(value);
  return {
    prompt: raw.prompt ?? "",
    imageSettings: record(raw.image_settings),
    generationSettings: record(raw.generation_settings),
    attachments: array(raw.attachments).map(mapWireAttachment),
    modelId: nullableString(raw.model_id),
    modelFamily: nullableString(raw.model_family),
    metadata: record(raw.metadata),
    layers: array(raw.layers).filter((item): item is string => typeof item === "string"),
    checksum: stringValue(raw.checksum),
  };
}

function snakeAttachment(value: PresetAttachment): Json {
  return { asset_id: value.assetId ?? undefined, output_version_id: value.outputVersionId ?? undefined, checksum: value.checksum ?? undefined, role: value.role ?? undefined, label: value.label ?? undefined, kind: value.kind ?? undefined, weight: value.weight ?? undefined };
}

function snakeInput(value: PresetInput): Json {
  return { name: value.name, description: value.description, prompt: value.prompt, image_settings: value.imageSettings, generation_settings: value.generationSettings, attachments: value.attachments.map(snakeAttachment), model_id: value.modelId ?? undefined, model_family: value.modelFamily ?? undefined, metadata: value.metadata };
}

function snakePatch(value: PresetPatch): Json {
  const raw = value as Record<string, unknown>;
  const result: Json = {};
  if ("name" in raw) result.name = raw.name;
  if ("description" in raw) result.description = raw.description;
  if ("prompt" in raw) result.prompt = raw.prompt;
  if ("imageSettings" in raw) result.image_settings = raw.imageSettings;
  if ("generationSettings" in raw) result.generation_settings = raw.generationSettings;
  if ("modelId" in raw) result.model_id = raw.modelId;
  if ("modelFamily" in raw) result.model_family = raw.modelFamily;
  if ("metadata" in raw) result.metadata = raw.metadata;
  if ("attachments" in raw) {
    const attachments = raw.attachments;
    result.attachments = Array.isArray(attachments) ? attachments.map(snakeAttachment) : attachments;
  }
  return result;
}

function snakeStack(value: PresetStack): Json {
  const override = value.localOverride;
  if (!override) return { preset_ids: value.presetIds };
  const { imageSettings, generationSettings, modelId, modelFamily, ...rest } = override;
  return {
    preset_ids: value.presetIds,
    local_override: {
      ...rest,
      ...(imageSettings !== undefined ? { image_settings: imageSettings } : {}),
      ...(generationSettings !== undefined ? { generation_settings: generationSettings } : {}),
      ...(modelId !== undefined ? { model_id: modelId } : {}),
      ...(modelFamily !== undefined ? { model_family: modelFamily } : {}),
    },
  };
}

/** Browser adapter for the authenticated, scoped Preset routes. */
export function createHttpPresetApiClient(options: PresetApiClientOptions = {}): PresetApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let payload: unknown;
      try { payload = await response.json(); } catch { payload = undefined; }
      const detail = record(payload).detail;
      const message = typeof detail === "string" ? detail : response.status === 409 ? "Preset conflict" : response.status === 403 ? "Preset access denied" : "Preset request failed";
      throw new StudioApiError(response.status, response.status === 409 ? "conflict" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : "request_error", message, response.status >= 500);
    }
    return await response.json() as T;
  }
  return {
    async list() { return mapList(await request<unknown>("/api/v1/presets")); },
    async create(input) { return mapRevision(await request<unknown>("/api/v1/presets", { method: "POST", body: JSON.stringify(snakeInput(input)) })); },
    async get(presetId) { return mapRevision(await request<unknown>(`/api/v1/presets/${encodeURIComponent(presetId)}`)); },
    async getRevision(presetId, revision) { return mapRevision(await request<unknown>(`/api/v1/presets/${encodeURIComponent(presetId)}/revisions/${encodeURIComponent(String(revision))}`)); },
    async patch(presetId, patch, expectedRevision) {
      const path = expectedRevision === undefined ? `/api/v1/presets/${encodeURIComponent(presetId)}` : `/api/v1/presets/${encodeURIComponent(presetId)}?expected_revision=${encodeURIComponent(String(expectedRevision))}`;
      return mapRevision(await request<unknown>(path, { method: "PATCH", body: JSON.stringify(snakePatch(patch)) }));
    },
    async remove(presetId) { const raw = record(await request<unknown>(`/api/v1/presets/${encodeURIComponent(presetId)}`, { method: "DELETE" })); return { presetId: stringValue(raw.preset_id, presetId), deleted: raw.deleted === true, revision: numberValue(raw.revision) }; },
    async resolve(stack) { return mapResolved(await request<unknown>("/api/v1/presets/resolve", { method: "POST", body: JSON.stringify(snakeStack(stack)) })); },
  };
}

export { mapAttachment, mapList, mapResolved, mapRevision, snakeInput, snakePatch, snakeStack };
