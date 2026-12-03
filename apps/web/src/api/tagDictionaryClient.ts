import type { AuthTransport } from "./auth";

/** Workspace Tag Dictionary (vocabulary for autocomplete), distinct from the
 * Prompt Library which stores user-authored prompt parts. */
export type TagCategory = "general" | "character" | "copyright" | "artist" | "meta" | "style" | "quality" | "rating" | "custom";
export type TagSource = "builtin" | "custom" | "imported";

export const TAG_CATEGORIES: readonly TagCategory[] = ["general", "character", "copyright", "artist", "meta", "style", "quality", "rating", "custom"];

export interface TagEntry {
  name: string;
  /** Prompt spelling (underscores as spaces except emoticon tags). */
  display: string;
  category: TagCategory;
  aliases: string[];
  jaAliases: string[];
  description: string;
  related: string[];
  postCount: number;
  favorite: boolean;
  source: TagSource;
  sources?: Record<string, Record<string, unknown>>;
  /** Alias that produced this suggestion, when it was not the name. */
  matched?: string;
}

export interface TagEntryInput {
  category: TagCategory;
  aliases?: string[];
  jaAliases?: string[];
  description?: string;
  related?: string[];
  postCount?: number;
  favorite?: boolean;
  sources?: Record<string, Record<string, unknown>>;
}

export interface TagImportResult {
  imported: number;
  updated: number;
  skipped: number;
  errors: string[];
}

export interface TagListQuery {
  query?: string;
  category?: TagCategory;
  favorite?: boolean;
  source?: TagSource;
  limit?: number;
  offset?: number;
}

export interface TagDictionaryApiClient {
  suggest(query: string, options?: { limit?: number; signal?: AbortSignal }): Promise<TagEntry[]>;
  related(tags: string[], options?: { limit?: number; signal?: AbortSignal }): Promise<TagEntry[]>;
  list(query?: TagListQuery): Promise<{ items: TagEntry[]; total: number }>;
  upsert(name: string, input: TagEntryInput): Promise<TagEntry>;
  setFavorite(name: string, favorite: boolean): Promise<TagEntry>;
  remove(name: string): Promise<void>;
  importEntries(format: "csv" | "json", content: string): Promise<TagImportResult>;
}

interface RawTagEntry {
  name: string;
  display: string;
  category: TagCategory;
  aliases: string[];
  ja_aliases: string[];
  description: string;
  related: string[];
  post_count: number;
  favorite: boolean;
  source: TagSource;
  sources?: Record<string, Record<string, unknown>>;
  matched?: string | null;
}

export function mapTagEntry(raw: RawTagEntry): TagEntry {
  return {
    name: raw.name,
    display: raw.display,
    category: raw.category,
    aliases: [...(raw.aliases ?? [])],
    jaAliases: [...(raw.ja_aliases ?? [])],
    description: raw.description ?? "",
    related: [...(raw.related ?? [])],
    postCount: raw.post_count ?? 0,
    favorite: Boolean(raw.favorite),
    source: raw.source,
    sources: raw.sources ?? {},
    ...(raw.matched ? { matched: raw.matched } : {}),
  };
}

export interface TagDictionaryClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  auth?: AuthTransport;
}

export function createHttpTagDictionaryApiClient(options: TagDictionaryClientOptions = {}): TagDictionaryApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;
  async function send<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    const token = options.getToken?.();
    headers.set("Accept", "application/json");
    if (init?.body) headers.set("Content-Type", "application/json");
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.auth?.fetch ?? fetchImpl)(`${baseUrl}/api/v1/tag-dictionary${path}`, { ...init, headers });
    if (!response.ok) {
      let detail = "";
      try {
        const body = await response.json() as { detail?: unknown };
        if (typeof body.detail === "string") detail = `: ${body.detail}`;
      } catch {
        // status-only message
      }
      throw new Error(`Tag Dictionary request failed (${response.status})${detail}`);
    }
    return (response.status === 204 ? undefined : await response.json()) as T;
  }
  const name = (value: string) => encodeURIComponent(value);
  return {
    async suggest(query, opts = {}) {
      const params = new URLSearchParams({ q: query, limit: String(opts.limit ?? 12) });
      const raw = await send<{ items: RawTagEntry[] }>(`/suggest?${params}`, { signal: opts.signal });
      return raw.items.map(mapTagEntry);
    },
    async related(tags, opts = {}) {
      if (!tags.length) return [];
      const params = new URLSearchParams({ limit: String(opts.limit ?? 12) });
      tags.slice(0, 64).forEach((tag) => params.append("tags", tag));
      const raw = await send<{ items: RawTagEntry[] }>(`/related?${params}`, { signal: opts.signal });
      return raw.items.map(mapTagEntry);
    },
    async list(query = {}) {
      const params = new URLSearchParams();
      if (query.query) params.set("q", query.query);
      if (query.category) params.set("category", query.category);
      if (query.favorite !== undefined) params.set("favorite", String(query.favorite));
      if (query.source) params.set("source", query.source);
      params.set("limit", String(query.limit ?? 100));
      params.set("offset", String(query.offset ?? 0));
      const raw = await send<{ items: RawTagEntry[]; total: number }>(`/entries?${params}`);
      return { items: raw.items.map(mapTagEntry), total: raw.total };
    },
    async upsert(tagName, input) {
      const body = {
        category: input.category,
        aliases: input.aliases ?? [],
        ja_aliases: input.jaAliases ?? [],
        description: input.description ?? "",
        related: input.related ?? [],
        post_count: input.postCount ?? 0,
        favorite: input.favorite ?? false,
        ...(input.sources ? { sources: input.sources } : {}),
      };
      return mapTagEntry(await send<RawTagEntry>(`/entries/${name(tagName)}`, { method: "PUT", body: JSON.stringify(body) }));
    },
    async setFavorite(tagName, favorite) {
      return mapTagEntry(await send<RawTagEntry>(`/entries/${name(tagName)}/favorite`, { method: "POST", body: JSON.stringify({ favorite }) }));
    },
    async remove(tagName) {
      await send<void>(`/entries/${name(tagName)}`, { method: "DELETE" });
    },
    async importEntries(format, content) {
      return await send<TagImportResult>("/import", { method: "POST", body: JSON.stringify({ format, content }) });
    },
  };
}

function normalizeName(value: string): string {
  return value.trim().replace(/\s+/g, "_").toLocaleLowerCase();
}

function displayName(value: string): string {
  return /[A-Za-z0-9]/.test(value) ? value.replace(/_/g, " ") : value;
}

/** Deterministic in-browser fake for simulation and component tests. */
export function createFakeTagDictionaryApiClient(seed: Array<Partial<TagEntry> & { name: string }> = FAKE_TAGS): TagDictionaryApiClient {
  const entries = new Map<string, TagEntry>();
  const put = (value: Partial<TagEntry> & { name: string }, source: TagSource = "builtin") => {
    const key = normalizeName(value.name);
    entries.set(key, {
      name: key,
      display: displayName(key),
      category: value.category ?? "general",
      aliases: value.aliases ?? [],
      jaAliases: value.jaAliases ?? [],
      description: value.description ?? "",
      related: value.related ?? [],
      postCount: value.postCount ?? 0,
      favorite: value.favorite ?? false,
      source: value.source ?? source,
      sources: value.sources ?? {},
    });
  };
  seed.forEach((item) => put(item));
  const score = (entry: TagEntry, query: string): number | undefined => {
    const normalized = normalizeName(query);
    if (!normalized) return undefined;
    let value: number | undefined;
    if (entry.name.startsWith(normalized)) value = 80;
    else if (entry.aliases.some((alias) => alias.startsWith(normalized))) value = 50;
    else if (entry.jaAliases.some((alias) => alias.includes(query.trim()))) value = 55;
    else if (entry.name.includes(normalized)) value = 30;
    return value === undefined ? undefined : value + (entry.favorite ? 40 : 0);
  };
  return {
    async suggest(query, opts = {}) {
      return [...entries.values()]
        .map((entry) => ({ entry, value: score(entry, query) }))
        .filter((item): item is { entry: TagEntry; value: number } => item.value !== undefined)
        .sort((left, right) => right.value - left.value || left.entry.name.localeCompare(right.entry.name))
        .slice(0, opts.limit ?? 12)
        .map((item) => ({ ...item.entry, ...(item.entry.jaAliases.find((alias) => alias.includes(query.trim())) && !item.entry.name.startsWith(normalizeName(query)) ? { matched: item.entry.jaAliases.find((alias) => alias.includes(query.trim())) } : {}) }));
    },
    async related(tags, opts = {}) {
      const present = new Set(tags.map(normalizeName));
      const names: string[] = [];
      for (const tag of [...present].reverse()) for (const related of entries.get(tag)?.related ?? []) if (!present.has(related) && !names.includes(related)) names.push(related);
      return names.slice(0, opts.limit ?? 12).map((name) => entries.get(name) ?? { name, display: displayName(name), category: "general", aliases: [], jaAliases: [], description: "", related: [], postCount: 0, favorite: false, source: "builtin" });
    },
    async list(query = {}) {
      let items = [...entries.values()];
      if (query.query) items = items.filter((entry) => score(entry, query.query ?? "") !== undefined);
      if (query.category) items = items.filter((entry) => entry.category === query.category);
      if (query.favorite !== undefined) items = items.filter((entry) => entry.favorite === query.favorite);
      if (query.source) items = items.filter((entry) => entry.source === query.source);
      items.sort((left, right) => Number(right.favorite) - Number(left.favorite) || left.name.localeCompare(right.name));
      const offset = query.offset ?? 0;
      return { items: items.slice(offset, offset + (query.limit ?? 100)), total: items.length };
    },
    async upsert(tagName, input) {
      const key = normalizeName(tagName);
      put({ name: key, sources: entries.get(key)?.sources, ...input, source: entries.get(key)?.source === "builtin" ? "builtin" : "custom" }, "custom");
      return entries.get(key) as TagEntry;
    },
    async setFavorite(tagName, favorite) {
      const entry = entries.get(normalizeName(tagName));
      if (!entry) throw new Error("Tag Dictionary request failed (404)");
      entry.favorite = favorite;
      return { ...entry };
    },
    async remove(tagName) {
      if (!entries.delete(normalizeName(tagName))) throw new Error("Tag Dictionary request failed (404)");
    },
    async importEntries(format, content) {
      let imported = 0;
      if (format === "csv") {
        for (const line of content.split(/\r?\n/)) {
          const [name, , count] = line.split(",");
          if (!name?.trim() || name.trim() === "name") continue;
          put({ name, postCount: Number(count) || 0 }, "imported");
          imported += 1;
        }
      } else {
        const parsed = JSON.parse(content) as Array<{ name: string }> | { entries: Array<{ name: string }> };
        for (const item of Array.isArray(parsed) ? parsed : parsed.entries) { put(item, "imported"); imported += 1; }
      }
      return { imported, updated: 0, skipped: 0, errors: [] };
    },
  };
}

const FAKE_TAGS: Array<Partial<TagEntry> & { name: string }> = [
  { name: "1girl", jaAliases: ["女の子1人"], related: ["solo", "looking_at_viewer"], postCount: 1000 },
  { name: "solo", jaAliases: ["ソロ"], related: ["1girl"], postCount: 900 },
  { name: "looking_at_viewer", jaAliases: ["カメラ目線"], aliases: ["eye_contact"], related: ["smile", "upper_body"], postCount: 800 },
  { name: "smile", jaAliases: ["笑顔"], related: ["open_mouth", "blush"], postCount: 700 },
  { name: "blush", jaAliases: ["赤面"], related: ["smile"], postCount: 600 },
  { name: "open_mouth", jaAliases: ["口を開ける"], postCount: 500 },
  { name: "blue_hair", jaAliases: ["青髪"], related: ["blue_eyes", "long_hair"], postCount: 400 },
  { name: "blue_eyes", jaAliases: ["青い目"], postCount: 390 },
  { name: "blonde_hair", jaAliases: ["金髪"], related: ["blue_eyes"], postCount: 380 },
  { name: "long_hair", jaAliases: ["ロングヘア"], postCount: 370 },
  { name: "upper_body", jaAliases: ["上半身"], postCount: 300 },
  { name: "twintails", jaAliases: ["ツインテール"], related: ["hair_ribbon"], postCount: 200 },
  { name: "hair_ribbon", jaAliases: ["髪のリボン"], postCount: 100 },
];
