import type { AuthTransport } from "./auth";
import type { PromptComponent } from "./variationProgramTypes";
import { mapComponent } from "./variationProgramClient";

export interface CatalogWork {
  workId: string;
  name: string;
  canonicalTag: string;
  category?: string;
  characterCount?: number;
}

export interface CatalogCharacter {
  characterId: string;
  name: string;
  canonicalTag: string;
  jaAliases: string[];
  /** Danbooru未取得はnull。実際の0件とは区別して表示する。 */
  postCount: number | null;
  favorite: boolean;
  works: CatalogWork[];
}

export interface CharacterCatalogQuery {
  query?: string;
  workId?: string;
  favorite?: boolean;
  limit?: number;
  offset?: number;
  signal?: AbortSignal;
}

export interface CharacterCatalogApiClient {
  listWorks(options?: { signal?: AbortSignal }): Promise<CatalogWork[]>;
  listCharacters(query?: CharacterCatalogQuery): Promise<{ items: CatalogCharacter[]; total: number }>;
  setFavorite(characterId: string, favorite: boolean): Promise<CatalogCharacter>;
  componentize(characterId: string, workId: string, idempotencyKey: string, expectedProjectId: string): Promise<PromptComponent>;
  previewImport(format: CatalogImportFormat, content: string): Promise<CatalogImportPreview>;
  commitImport(previewId: string, checksum: string, selectedCandidateIds: string[], idempotencyKey: string): Promise<CatalogImportResult>;
}

export type CatalogImportFormat = "candidate_json" | "legacy_export";
export interface CatalogImportPreview {
  preview_id: string;
  checksum: string;
  works: Array<{ work_key: string; name: string; canonical_tag: string; category: string }>;
  candidates: Array<{ candidate_id: string; work_key: string; name: string; canonical_tag: string; post_count: number | null; overlap: number | null; selected_by_default: boolean }>;
  errors: string[];
  warnings: string[];
}
export interface CatalogImportResult {
  imported_works: number;
  imported_characters: number;
  updated_characters: number;
  skipped: number;
  replayed: boolean;
}

interface RawWork {
  work_id: string;
  name: string;
  canonical_tag: string;
  category?: string;
  character_count?: number;
}
interface RawCharacter {
  character_id: string;
  name: string;
  canonical_tag: string;
  ja_aliases: string[];
  post_count: number | null;
  favorite: boolean;
  works: RawWork[];
}
const mapWork = (raw: RawWork): CatalogWork => ({ workId: raw.work_id, name: raw.name, canonicalTag: raw.canonical_tag, category: raw.category, characterCount: raw.character_count });
const mapCharacter = (raw: RawCharacter): CatalogCharacter => ({ characterId: raw.character_id, name: raw.name, canonicalTag: raw.canonical_tag, jaAliases: raw.ja_aliases ?? [], postCount: raw.post_count, favorite: raw.favorite, works: raw.works.map(mapWork) });

export interface CharacterCatalogClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export function createHttpCharacterCatalogApiClient(options: CharacterCatalogClientOptions = {}): CharacterCatalogApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function send<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}/api/v1/character-catalog${path}`, { ...init, headers });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json() as { detail?: unknown };
        if (typeof body.detail === "string") detail = `: ${body.detail}`;
        else if (body.detail && typeof body.detail === "object" && "message" in body.detail && typeof body.detail.message === "string") detail = `: ${body.detail.message}`;
      } catch { /* ステータスだけでも再試行可能なエラーを表示する。 */ }
      throw new Error(`キャラクター一覧の操作に失敗しました (${response.status})${detail}`);
    }
    return await response.json() as T;
  }
  return {
    async listWorks(opts = {}) {
      const result = await send<{ items: RawWork[] }>("/works", { signal: opts.signal });
      return result.items.map(mapWork);
    },
    async listCharacters(query = {}) {
      const params = new URLSearchParams({ limit: String(query.limit ?? 50), offset: String(query.offset ?? 0) });
      if (query.query) params.set("q", query.query);
      if (query.workId) params.set("work_id", query.workId);
      if (query.favorite !== undefined) params.set("favorite", String(query.favorite));
      const result = await send<{ items: RawCharacter[]; total: number }>(`/characters?${params}`, { signal: query.signal });
      return { items: result.items.map(mapCharacter), total: result.total };
    },
    async setFavorite(characterId, favorite) {
      return mapCharacter(await send<RawCharacter>(`/characters/${encodeURIComponent(characterId)}/favorite`, { method: "POST", body: JSON.stringify({ favorite }) }));
    },
    async componentize(characterId, workId, idempotencyKey, expectedProjectId) {
      if (!expectedProjectId) throw new Error("Projectを確認してからキャラクターを選択してください。");
      return mapComponent(await send<unknown>(`/characters/${encodeURIComponent(characterId)}/componentize`, { method: "POST", body: JSON.stringify({ work_id: workId, idempotency_key: idempotencyKey, expected_project_id: expectedProjectId }) }));
    },
    previewImport(format, content) {
      return send<CatalogImportPreview>("/imports/preview", { method: "POST", body: JSON.stringify({ format, content }) });
    },
    commitImport(previewId, checksum, selectedCandidateIds, idempotencyKey) {
      return send<CatalogImportResult>(`/imports/${encodeURIComponent(previewId)}/commit`, { method: "POST", body: JSON.stringify({ checksum, selected_candidate_ids: selectedCandidateIds, idempotency_key: idempotencyKey }) });
    },
  };
}
