import type { AuthTransport } from "./auth";

export interface H3LoraSelection {
  adapterId: string;
  strength: number;
}

export interface H3LoraOption {
  id: string;
  label: string;
}

export interface H3LoraPreset {
  presetId: string;
  revisionId: string;
  revision: number;
  name: string;
  description: string;
  loras: H3LoraSelection[];
  stale: boolean;
  missingAdapterIds: string[];
  inventoryAvailable: boolean;
  recipeKind: "user_h3_lora_combo";
  recipeNotice: string;
  createdAt?: string;
  checksum?: string;
}

export interface H3LoraPresetList {
  items: H3LoraPreset[];
  total: number;
  inventoryAvailable: boolean;
}

export type H3LoraCatalogCandidateStatus = "available" | "candidate_unavailable";

export interface H3LoraCatalogLoraCandidate {
  candidateId: string;
  label: string;
  adapterId?: string;
  strength?: number;
  trigger: string;
  notes: string;
  status: H3LoraCatalogCandidateStatus;
  reason?: string;
  origin: string;
}

export interface H3LoraCatalogCombinationCandidate {
  candidateId: string;
  label: string;
  use: string;
  members: Array<{ candidateId: string; adapterId?: string; status: H3LoraCatalogCandidateStatus; reason?: string }>;
  loras: H3LoraSelection[];
  status: H3LoraCatalogCandidateStatus;
  reason?: string;
  origin: string;
}

export interface H3LoraCatalogTemplateCandidate {
  candidateId: string;
  label: string;
  prompt: string;
  status: H3LoraCatalogCandidateStatus;
  reason?: string;
}

export interface H3LoraCatalog {
  schema: "h3-nsfw-lora-notes/v1";
  available: boolean;
  inventoryAvailable: boolean;
  revision?: string;
  origin: string;
  reason?: string;
  loras: H3LoraCatalogLoraCandidate[];
  combinations: H3LoraCatalogCombinationCandidate[];
  templates: H3LoraCatalogTemplateCandidate[];
}

export interface H3LoraRecommendationImport {
  presetId: string;
  revisionId: string;
  revision: number;
  checksum?: string;
  candidateId: string;
  resourceId: string;
  origin: string;
  recommendation: JsonRecord;
}

export interface H3LoraPresetInput {
  name: string;
  description?: string;
  loras: readonly H3LoraSelection[];
}

export interface H3LoraPresetClient {
  list(): Promise<H3LoraPresetList>;
  save(input: H3LoraPresetInput): Promise<H3LoraPreset>;
  get(presetId: string): Promise<H3LoraPreset>;
  apply(presetId: string): Promise<H3LoraPreset>;
  listCatalog?(): Promise<H3LoraCatalog>;
  importCatalogRecommendation?(candidateId: string): Promise<H3LoraRecommendationImport>;
  importCatalogCombination?(candidateId: string): Promise<H3LoraPreset>;
}

export interface H3LoraPresetClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export type H3LoraPresetErrorCode = "unauthorized" | "forbidden" | "not_found" | "invalid_request" | "conflict" | "inventory_unavailable" | "request_error";

export class H3LoraPresetError extends Error {
  readonly status: number;
  readonly code: H3LoraPresetErrorCode;
  readonly missingAdapterIds: string[];

  constructor(status: number, code: H3LoraPresetErrorCode, message: string, missingAdapterIds: string[] = []) {
    super(message);
    this.name = "H3LoraPresetError";
    this.status = status;
    this.code = code;
    this.missingAdapterIds = missingAdapterIds;
  }
}

type JsonRecord = Record<string, unknown>;

const record = (value: unknown): JsonRecord => value && typeof value === "object" && !Array.isArray(value) ? value as JsonRecord : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const stringValue = (value: unknown, fallback = ""): string => typeof value === "string" ? value : fallback;
const numberValue = (value: unknown, fallback = 0): number => typeof value === "number" && Number.isFinite(value) ? value : fallback;
const boolValue = (value: unknown, fallback = false): boolean => typeof value === "boolean" ? value : fallback;
const ADAPTER_ID = /^wad_[A-Za-z0-9_-]{8,160}$/u;

function mapSelection(value: unknown): H3LoraSelection {
  const raw = record(value);
  const adapterId = stringValue(raw.adapter_id ?? raw.adapterId);
  const strength = raw.strength;
  if (!ADAPTER_ID.test(adapterId) || typeof strength !== "number" || !Number.isFinite(strength) || strength < 0 || strength > 2) {
    throw new H3LoraPresetError(422, "request_error", "The server returned an invalid H3 LoRA selection.");
  }
  return { adapterId, strength };
}

export function normalizeH3LoraSelection(value: unknown): H3LoraSelection {
  return mapSelection(value);
}

function mapSelections(value: unknown): H3LoraSelection[] {
  const values = array(value);
  if (values.length > 8) throw new H3LoraPresetError(422, "request_error", "The server returned an invalid H3 LoRA combination.");
  const ids = new Set<string>();
  return values.map((item) => {
    const selection = mapSelection(item);
    if (ids.has(selection.adapterId)) throw new H3LoraPresetError(422, "request_error", "The server returned duplicate H3 LoRAs.");
    ids.add(selection.adapterId);
    return selection;
  });
}

function mapPreset(value: unknown): H3LoraPreset {
  const raw = record(value);
  const recipeKind = stringValue(raw.recipe_kind ?? raw.recipeKind, "user_h3_lora_combo");
  if (recipeKind !== "user_h3_lora_combo") throw new H3LoraPresetError(422, "request_error", "The server returned an invalid H3 LoRA preset.");
  const loras = mapSelections(raw.loras);
  return {
    presetId: stringValue(raw.preset_id ?? raw.presetId),
    revisionId: stringValue(raw.revision_id ?? raw.revisionId),
    revision: numberValue(raw.revision, 1),
    name: stringValue(raw.name),
    description: stringValue(raw.description),
    loras,
    stale: boolValue(raw.stale),
    missingAdapterIds: array(raw.missing_adapter_ids ?? raw.missingAdapterIds).filter((item): item is string => typeof item === "string"),
    inventoryAvailable: boolValue(raw.inventory_available ?? raw.inventoryAvailable, true),
    recipeKind,
    recipeNotice: stringValue(raw.recipe_notice ?? raw.recipeNotice, "User-saved H3 LoRA recipe; recommendations are not stored."),
    createdAt: typeof (raw.created_at ?? raw.createdAt) === "string" ? String(raw.created_at ?? raw.createdAt) : undefined,
    checksum: typeof raw.checksum === "string" ? raw.checksum : undefined,
  };
}

function mapList(value: unknown): H3LoraPresetList {
  const raw = Array.isArray(value) ? { items: value } : record(value);
  const items = array(raw.items).map(mapPreset);
  return {
    items,
    total: numberValue(raw.total, items.length),
    inventoryAvailable: boolValue(raw.inventory_available ?? raw.inventoryAvailable, items.every((item) => item.inventoryAvailable)),
  };
}

function mapCatalogLora(value: unknown): H3LoraCatalogLoraCandidate {
  const raw = record(value);
  const rawAdapterId = raw.adapter_id ?? raw.adapterId;
  const adapterId = typeof rawAdapterId === "string" ? rawAdapterId : undefined;
  if (adapterId !== undefined && !ADAPTER_ID.test(adapterId)) throw new H3LoraPresetError(422, "request_error", "The server returned an invalid H3 LoRA catalog candidate.");
  const strength = typeof raw.strength === "number" && Number.isFinite(raw.strength) ? raw.strength : undefined;
  if (strength !== undefined && (strength < 0 || strength > 2)) throw new H3LoraPresetError(422, "request_error", "The server returned an invalid H3 LoRA catalog strength.");
  return {
    candidateId: stringValue(raw.candidate_id ?? raw.candidateId),
    label: stringValue(raw.label),
    adapterId,
    strength,
    trigger: stringValue(raw.trigger),
    notes: stringValue(raw.notes),
    status: raw.status === "available" ? "available" : "candidate_unavailable",
    reason: typeof raw.reason === "string" ? raw.reason : undefined,
    origin: stringValue(raw.origin, "配置済み設定・未検証"),
  };
}

function mapCatalogCombination(value: unknown): H3LoraCatalogCombinationCandidate {
  const raw = record(value);
  return {
    candidateId: stringValue(raw.candidate_id ?? raw.candidateId),
    label: stringValue(raw.label),
    use: stringValue(raw.use),
    members: array(raw.members).map((member) => {
      const item = record(member);
      return {
        candidateId: stringValue(item.candidate_id ?? item.candidateId),
        adapterId: typeof (item.adapter_id ?? item.adapterId) === "string" ? String(item.adapter_id ?? item.adapterId) : undefined,
        status: item.status === "available" ? "available" : "candidate_unavailable",
        reason: typeof item.reason === "string" ? item.reason : undefined,
      };
    }),
    loras: array(raw.loras).map(mapSelection),
    status: raw.status === "available" ? "available" : "candidate_unavailable",
    reason: typeof raw.reason === "string" ? raw.reason : undefined,
    origin: stringValue(raw.origin, "配置済み設定・未検証"),
  };
}

function mapCatalogTemplate(value: unknown): H3LoraCatalogTemplateCandidate {
  const raw = record(value);
  return {
    candidateId: stringValue(raw.candidate_id ?? raw.candidateId),
    label: stringValue(raw.label),
    prompt: stringValue(raw.prompt),
    status: raw.status === "available" ? "available" : "candidate_unavailable",
    reason: typeof raw.reason === "string" ? raw.reason : undefined,
  };
}

function mapCatalog(value: unknown): H3LoraCatalog {
  const raw = record(value);
  if (raw.schema !== "h3-nsfw-lora-notes/v1") throw new H3LoraPresetError(422, "request_error", "The server returned an unsupported H3 LoRA catalog.");
  return {
    schema: "h3-nsfw-lora-notes/v1",
    available: raw.available === true,
    inventoryAvailable: raw.inventory_available === true || raw.inventoryAvailable === true,
    revision: typeof raw.revision === "string" ? raw.revision : undefined,
    origin: stringValue(raw.origin, "配置済み設定・未検証"),
    reason: typeof raw.reason === "string" ? raw.reason : undefined,
    loras: array(raw.loras).map(mapCatalogLora),
    combinations: array(raw.combinations).map(mapCatalogCombination),
    templates: array(raw.templates).map(mapCatalogTemplate),
  };
}

function mapRecommendationImport(value: unknown): H3LoraRecommendationImport {
  const raw = record(value);
  const checksum = stringValue(raw.checksum) || undefined;
  if (checksum && !/^[a-f0-9]{64}$/u.test(checksum)) throw new H3LoraPresetError(422, "request_error", "The server returned an invalid recommendation Preset checksum.");
  return {
    presetId: stringValue(raw.preset_id ?? raw.presetId),
    revisionId: stringValue(raw.revision_id ?? raw.revisionId),
    revision: numberValue(raw.revision, 1),
    ...(checksum ? { checksum } : {}),
    candidateId: stringValue(raw.candidate_id ?? raw.candidateId),
    resourceId: stringValue(raw.resource_id ?? raw.resourceId),
    origin: stringValue(raw.origin, "配置済み設定・未検証"),
    recommendation: record(raw.recommendation),
  };
}

function wireSelection(value: H3LoraSelection): JsonRecord {
  if (!ADAPTER_ID.test(value.adapterId) || typeof value.strength !== "number" || !Number.isFinite(value.strength) || value.strength < 0 || value.strength > 2) {
    throw new H3LoraPresetError(422, "invalid_request", "Select an available H3 LoRA and a strength from 0 to 2.");
  }
  return { adapter_id: value.adapterId, strength: value.strength };
}

function wireInput(input: H3LoraPresetInput): JsonRecord {
  const name = input.name.trim();
  if (!name || name.length > 160) throw new H3LoraPresetError(422, "invalid_request", "Enter a name for the H3 LoRA combination.");
  if (!Array.isArray(input.loras) || input.loras.length > 8) throw new H3LoraPresetError(422, "invalid_request", "Select up to 8 H3 LoRAs.");
  const ids = new Set<string>();
  const loras = input.loras.map((item) => {
    if (ids.has(item.adapterId)) throw new H3LoraPresetError(422, "invalid_request", "H3 LoRA selections must not contain duplicates.");
    ids.add(item.adapterId);
    return wireSelection(item);
  });
  return { name, description: (input.description ?? "").trim(), loras };
}

/** Browser adapter for the authenticated, scoped H3 LoRA preset routes. */
export function createHttpH3LoraPresetClient(options: H3LoraPresetClientOptions = {}): H3LoraPresetClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/u, "");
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
      const body = record(payload);
      const detail = record(body.detail ?? body.error);
      const missing = array(detail.missing_adapter_ids ?? body.missing_adapter_ids).filter((item): item is string => typeof item === "string");
      const code = stringValue(detail.code ?? body.code);
      const mappedCode: H3LoraPresetErrorCode = response.status === 401 ? "unauthorized" : response.status === 403 ? "forbidden" : response.status === 404 ? "not_found" : response.status === 409 ? "conflict" : response.status === 422 ? "invalid_request" : response.status === 503 && code === "h3_lora_inventory_unavailable" ? "inventory_unavailable" : "request_error";
      const fallback = mappedCode === "conflict" ? "The saved H3 LoRA combination is stale." : mappedCode === "inventory_unavailable" ? "The live H3 LoRA inventory is unavailable." : "H3 LoRA preset request failed.";
      throw new H3LoraPresetError(response.status, mappedCode, stringValue(detail.message ?? body.message, fallback), missing);
    }
    return await response.json() as T;
  }

  return {
    async list() { return mapList(await request<unknown>("/api/v1/h3/lora-presets")); },
    async save(input) { return mapPreset(await request<unknown>("/api/v1/h3/lora-presets", { method: "POST", body: JSON.stringify(wireInput(input)) })); },
    async get(presetId) { return mapPreset(await request<unknown>(`/api/v1/h3/lora-presets/${encodeURIComponent(presetId)}`)); },
    async apply(presetId) { return mapPreset(await request<unknown>(`/api/v1/h3/lora-presets/${encodeURIComponent(presetId)}/apply`, { method: "POST" })); },
    async listCatalog() { return mapCatalog(await request<unknown>("/api/v1/h3/lora-presets/catalog")); },
    async importCatalogRecommendation(candidateId) {
      if (!/^h3c_[A-Za-z0-9_-]{8,160}$/u.test(candidateId)) throw new H3LoraPresetError(422, "invalid_request", "The H3 LoRA catalog candidate is invalid.");
      return mapRecommendationImport(await request<unknown>("/api/v1/h3/lora-presets/catalog/import-recommendation", { method: "POST", body: JSON.stringify({ candidate_id: candidateId }) }));
    },
    async importCatalogCombination(candidateId) {
      if (!/^h3c_[A-Za-z0-9_-]{8,160}$/u.test(candidateId)) throw new H3LoraPresetError(422, "invalid_request", "The H3 LoRA catalog candidate is invalid.");
      return mapPreset(await request<unknown>("/api/v1/h3/lora-presets/catalog/import-combination", { method: "POST", body: JSON.stringify({ candidate_id: candidateId }) }));
    },
  };
}

export const createH3LoraPresetClient = createHttpH3LoraPresetClient;

export { mapCatalog, mapCatalogCombination, mapCatalogLora, mapCatalogTemplate, mapList, mapPreset, mapRecommendationImport, mapSelection, mapSelections, wireInput, wireSelection };
