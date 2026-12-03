import type { AuthTransport } from "./auth";

export interface SharedProfile { name: string; management_name?: string; aliases?: string[]; description?: string; personality_summary?: string; tone?: string; example_messages?: unknown; appearance?: unknown; kind?: string }
export interface SharedRevision { shared_id: string; revision_id: string; revision: number; profile: SharedProfile; canonical_checksum: string }
export interface RemoteCharacter { shared_id: string; name: string; management_name: string; revision: number; kind: string }
export interface AdoptedCharacter extends SharedRevision { connection_id: string; base_url: string; owner_user_id: string; version: number; adopted_at: string }
export interface SharedLink { asset_type: string; asset_id: string; project_id?: string }
export interface LinkCandidate extends SharedLink { connection_id: string; shared_id: string; name: string; management_name: string; kind: string; adopted: boolean }
export interface SharedPreview { preview_id: string; connection_id: string; revision: SharedRevision; expected_version: number; diff: Array<{ field: string; before: unknown; after: unknown }>; current_revision?: number | null; is_current?: boolean }
export interface SharedSnapshot { revision_id: string; revision: number; profile: SharedProfile; canonical_checksum: string; fetched_at: string; adopted: boolean }
export interface SharedCharacterClient {
  status(): Promise<{ status: string; connection?: { connection_id: string } }>;
  remote(): Promise<{ status: string; connection_id?: string; profiles: RemoteCharacter[] }>;
  head(sharedId: string): Promise<{ head_revision_id: string }>;
  adopted(): Promise<{ items: AdoptedCharacter[] }>;
  preview(revisionId: string): Promise<SharedPreview>;
  previewNumber(sharedId: string, revision: number): Promise<SharedPreview>;
  snapshots(item: AdoptedCharacter): Promise<{ items: SharedSnapshot[] }>;
  previewSnapshot(item: AdoptedCharacter, revisionId: string): Promise<SharedPreview>;
  adopt(preview: SharedPreview): Promise<unknown>;
  checkUpdate(item: AdoptedCharacter): Promise<{ head?: SharedRevision; diff: Array<{ field: string; before: unknown; after: unknown }>; withdrawn: boolean; has_update: boolean }>;
  links(item: AdoptedCharacter): Promise<{ items: SharedLink[] }>;
  link(item: AdoptedCharacter, assetType: string, assetId: string): Promise<unknown>;
  unlink(item: AdoptedCharacter, link: SharedLink): Promise<unknown>;
  candidates(): Promise<{ items: LinkCandidate[] }>;
  applyCandidates(items: LinkCandidate[]): Promise<unknown>;
  reverseAll(): Promise<{ items: Array<{ asset_type: string; asset_id: string; character: AdoptedCharacter }> }>;
  reverse(assetType: string, assetId: string): Promise<{ items: AdoptedCharacter[] }>;
}

export function createHttpSharedCharacterClient(options: { baseUrl?: string; getToken?: () => string | undefined; fetchImpl?: typeof fetch; auth?: AuthTransport } = {}): SharedCharacterClient {
  const base = (options.baseUrl ?? "").replace(/\/$/, "") + "/api/v1/shared-characters";
  async function send<T>(path: string, method = "GET", body?: unknown): Promise<T> {
    const headers = new Headers({ Accept: "application/json" });
    if (body !== undefined) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? options.fetchImpl ?? fetch)(base + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    if (!response.ok) {
      let message = "";
      try { const value = await response.json() as { error?: { message?: string }; detail?: string | { message?: string } }; message = value.error?.message ?? (typeof value.detail === "string" ? value.detail : value.detail?.message ?? ""); } catch { /* status is enough */ }
      throw new Error(`共有キャラクターの操作に失敗しました (${response.status})${message ? `: ${message}` : ""}`);
    }
    if (response.status === 204) return undefined as T;
    return await response.json() as T;
  }
  const path = (item: AdoptedCharacter) => `/adopted/${encodeURIComponent(item.shared_id)}`;
  const connection = (item: AdoptedCharacter) => `?connection_id=${encodeURIComponent(item.connection_id)}`;
  return {
    status: () => send("/status"), remote: () => send("/remote"), adopted: () => send("/adopted"),
    head: id => send(`/remote/${encodeURIComponent(id)}`),
    preview: id => send(`/revisions/${encodeURIComponent(id)}/preview`, "POST"),
    previewNumber: (id, revision) => send(`/remote/${encodeURIComponent(id)}/revisions/${encodeURIComponent(String(revision))}/preview`, "POST"),
    snapshots: item => send(`${path(item)}/snapshots${connection(item)}`),
    previewSnapshot: (item, revisionId) => send(`${path(item)}/snapshots/${encodeURIComponent(revisionId)}/preview${connection(item)}`, "POST"),
    adopt: preview => send(`/previews/${encodeURIComponent(preview.preview_id)}/adopt`, "POST", { expected_checksum: preview.revision.canonical_checksum, expected_version: preview.expected_version, idempotency_key: crypto.randomUUID() }),
    checkUpdate: item => send(`${path(item)}/check-update${connection(item)}`),
    links: item => send(`${path(item)}/links${connection(item)}`),
    link: (item, assetType, assetId) => send(`${path(item)}/links${connection(item)}`, "POST", { asset_type: assetType, asset_id: assetId }),
    unlink: (item, link) => send(`${path(item)}/links/${encodeURIComponent(link.asset_type)}/${encodeURIComponent(link.asset_id)}${connection(item)}`, "DELETE"),
    candidates: () => send("/link-candidates"), applyCandidates: items => send("/link-candidates/apply", "POST", { items: items.map(({ connection_id, shared_id, asset_type, asset_id }) => ({ connection_id, shared_id, asset_type, asset_id })) }),
    reverseAll: () => send("/asset-links"),
    reverse: (type, id) => send(`/assets/${encodeURIComponent(type)}/${encodeURIComponent(id)}/shared-characters`),
  };
}
