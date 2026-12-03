import { promptTagKey, promptTagKeys, stripPromptComments } from "./promptText";

export type PromptSearchSource = "history" | "library";

export interface PromptSearchEntry {
  id: string;
  source: PromptSearchSource;
  prompt: string;
  label?: string;
  createdAt?: string;
  /** Number of history outputs sharing this exact prompt. */
  count?: number;
  /** Opaque reference back to the originating record (never rendered). */
  ref?: unknown;
}

export interface PromptSearchQuery {
  text?: string;
  include?: string[];
  exclude?: string[];
  sources?: PromptSearchSource[];
}

export function parseTagList(value: string): string[] {
  return value.split(/[,\n、]/).map((item) => promptTagKey(item)).filter(Boolean);
}

/** Collapse identical history prompts (keeping the newest) so results stay scannable. */
export function dedupeHistoryPrompts(entries: PromptSearchEntry[]): PromptSearchEntry[] {
  const byPrompt = new Map<string, PromptSearchEntry>();
  for (const entry of entries) {
    const key = stripPromptComments(entry.prompt).trim();
    if (!key) continue;
    const existing = byPrompt.get(key);
    if (!existing) byPrompt.set(key, { ...entry, count: 1 });
    else {
      existing.count = (existing.count ?? 1) + 1;
      if ((entry.createdAt ?? "") > (existing.createdAt ?? "")) Object.assign(existing, { ...entry, count: existing.count });
    }
  }
  return [...byPrompt.values()];
}

export function searchPrompts(entries: PromptSearchEntry[], query: PromptSearchQuery, limit = 200): PromptSearchEntry[] {
  const include = (query.include ?? []).map(promptTagKey).filter(Boolean);
  const exclude = (query.exclude ?? []).map(promptTagKey).filter(Boolean);
  const text = (query.text ?? "").trim().toLocaleLowerCase();
  const sources = query.sources?.length ? new Set(query.sources) : undefined;
  const results: PromptSearchEntry[] = [];
  for (const entry of entries) {
    if (sources && !sources.has(entry.source)) continue;
    const keys = new Set(promptTagKeys(entry.prompt));
    if (include.some((tag) => !keys.has(tag))) continue;
    if (exclude.some((tag) => keys.has(tag))) continue;
    if (text && !`${entry.prompt} ${entry.label ?? ""}`.toLocaleLowerCase().includes(text)) continue;
    results.push(entry);
  }
  results.sort((left, right) => (right.createdAt ?? "").localeCompare(left.createdAt ?? "") || (right.count ?? 0) - (left.count ?? 0));
  return results.slice(0, limit);
}
