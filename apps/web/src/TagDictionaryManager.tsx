import { useCallback, useEffect, useRef, useState } from "react";
import { readFileText } from "./WildcardManager";
import { TAG_CATEGORIES, type TagCategory, type TagDictionaryApiClient, type TagEntry, type TagSource } from "./api/tagDictionaryClient";

interface TagForm {
  name: string;
  category: TagCategory;
  aliases: string;
  jaAliases: string;
  related: string;
  description: string;
  existing: boolean;
}

const EMPTY_FORM: TagForm = { name: "", category: "custom", aliases: "", jaAliases: "", related: "", description: "", existing: false };
const PAGE = 100;
function galleryInfo(entry: TagEntry): { url: string; score?: number } | undefined {
  const gallery = entry.sources?.tags_gallery;
  if (!gallery || typeof gallery.url !== "string") return undefined;
  try {
    const url = new URL(gallery.url);
    if (url.protocol !== "https:" || url.hostname !== "tags.gallery" || url.port || url.username || url.password) return undefined;
    const models = gallery.models as Record<string, unknown> | undefined;
    const v5 = models?.v5 as Record<string, unknown> | undefined;
    const score = typeof v5?.top_score === "number" && Number.isFinite(v5.top_score) ? v5.top_score : undefined;
    return { url: url.href, score };
  } catch {
    return undefined;
  }
}

function GallerySource({ entry }: { entry: TagEntry }) {
  const gallery = galleryInfo(entry);
  if (!gallery) return null;
  return <div className="form-hint"><a href={gallery.url} target="_blank" rel="noopener noreferrer">tags.gallery で見本</a>{gallery.score !== undefined && ` · V5 top_score: ${gallery.score}`}</div>;
}

const split = (value: string) => value.split(/[,、\n]/).map((item) => item.trim()).filter(Boolean);

/** Library management for the workspace Tag Dictionary. The dictionary is
 * vocabulary only; saved prompt parts remain in Prompt Library. */
export function TagDictionaryManager({ apiClient }: { apiClient: TagDictionaryApiClient }) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<TagCategory | "">("");
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [source, setSource] = useState<TagSource | "">("");
  const [items, setItems] = useState<TagEntry[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [form, setForm] = useState<TagForm>(EMPTY_FORM);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async (nextOffset = 0) => {
    setBusy(true);
    setError(undefined);
    try {
      const result = await apiClient.list({ query: query.trim() || undefined, category: category || undefined, favorite: favoriteOnly ? true : undefined, source: source || undefined, limit: PAGE, offset: nextOffset });
      setItems(result.items);
      setTotal(result.total);
      setOffset(nextOffset);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The Tag Dictionary is unavailable.");
    } finally {
      setBusy(false);
    }
  }, [apiClient, category, favoriteOnly, query, source]);

  useEffect(() => {
    if (!open) return undefined;
    const timer = window.setTimeout(() => { void load(0); }, 200);
    return () => window.clearTimeout(timer);
  }, [load, open]);

  const act = async (label: string, action: () => Promise<void>) => {
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      await action();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : `${label} failed.`);
    } finally {
      setBusy(false);
    }
  };

  const toggleFavorite = (entry: TagEntry) => act("Favorite", async () => {
    const next = await apiClient.setFavorite(entry.name, !entry.favorite);
    setItems((current) => current.map((item) => (item.name === next.name ? next : item)));
  });
  const remove = (entry: TagEntry) => act("Delete", async () => {
    await apiClient.remove(entry.name);
    setItems((current) => current.filter((item) => item.name !== entry.name));
    setNotice(entry.source === "builtin" ? `Hidden “${entry.display}” in this workspace.` : `Deleted “${entry.display}”.`);
  });
  const save = () => act("Save", async () => {
    const saved = await apiClient.upsert(form.name, { category: form.category, aliases: split(form.aliases), jaAliases: split(form.jaAliases), related: split(form.related), description: form.description.trim(), favorite: items.find((item) => item.name === form.name)?.favorite ?? false });
    setItems((current) => [saved, ...current.filter((item) => item.name !== saved.name)]);
    setForm(EMPTY_FORM);
    setNotice(`Saved “${saved.display}”.`);
  });
  const importFile = (file: File) => act("Import", async () => {
    const format = /\.json$/i.test(file.name) ? "json" : "csv";
    const result = await apiClient.importEntries(format, await readFileText(file));
    setNotice(`Imported ${result.imported}, updated ${result.updated}, skipped ${result.skipped}.${result.errors.length ? ` ${result.errors.slice(0, 3).join(" · ")}` : ""}`);
    await load(0);
  });

  return <details className="library-manager" aria-label="Tag Dictionary" onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}>
    <summary>Tag Dictionary</summary>
    {open && <>
    <p className="form-hint">Vocabulary for prompt autocomplete and Related Tags. Favorites rank first. Import a tag CSV (<code>name,category,count,aliases</code>) or JSON locally; large dictionaries stay in the database, not in the repository.</p>
    {error && <p className="form-error" role="alert">{error}</p>}
    {notice && <p className="form-hint" role="status">{notice}</p>}
    <div className="library-manager-row">
      <label>Search tags<input className="studio-input" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="tag, alias or 日本語" /></label>
      <label>Category<select className="studio-select" value={category} onChange={(event) => setCategory(event.target.value as TagCategory | "")}><option value="">All</option>{TAG_CATEGORIES.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
      <label>Source<select className="studio-select" value={source} onChange={(event) => setSource(event.target.value as TagSource | "")}><option value="">All</option><option value="builtin">Starter</option><option value="custom">Custom</option><option value="imported">Imported</option></select></label>
      <label className="prompt-tools-check"><input type="checkbox" checked={favoriteOnly} onChange={(event) => setFavoriteOnly(event.target.checked)} />Favorites</label>
      <button type="button" className="secondary-button tiny" onClick={() => fileRef.current?.click()} disabled={busy}>Import CSV / JSON…</button>
      <input ref={fileRef} className="sr-only" type="file" accept=".csv,.json,text/csv,application/json" aria-label="Tag dictionary file" onChange={(event) => { const file = event.target.files?.[0]; event.target.value = ""; if (file) void importFile(file); }} />
    </div>
    <div className="tag-dictionary-table-wrap">
      <table className="tag-dictionary-table">
        <thead><tr><th scope="col">Tag</th><th scope="col">Aliases</th><th scope="col">Category</th><th scope="col">Actions</th></tr></thead>
        <tbody>
          {items.map((entry) => <tr key={entry.name}>
            <td><strong>{entry.display}</strong>{entry.description && <div className="form-hint">{entry.description}</div>}<GallerySource entry={entry} /></td>
            <td>{[...entry.jaAliases, ...entry.aliases].slice(0, 6).join(", ")}</td>
            <td>{entry.category}<div className="form-hint">{entry.source}{entry.postCount ? ` · ${entry.postCount}` : ""}</div></td>
            <td><div className="library-manager-row">
              <button type="button" className="icon-button" aria-pressed={entry.favorite} aria-label={`${entry.favorite ? "Unfavorite" : "Favorite"} ${entry.display}`} onClick={() => void toggleFavorite(entry)} disabled={busy}>{entry.favorite ? "★" : "☆"}</button>
              <button type="button" className="text-button tiny" onClick={() => setForm({ name: entry.name, category: entry.category, aliases: entry.aliases.join(", "), jaAliases: entry.jaAliases.join(", "), related: entry.related.join(", "), description: entry.description, existing: true })}>Edit</button>
              <button type="button" className="text-button tiny" aria-label={`${entry.source === "builtin" ? "Hide" : "Delete"} ${entry.display}`} onClick={() => void remove(entry)} disabled={busy}>{entry.source === "builtin" ? "Hide" : "Delete"}</button>
            </div></td>
          </tr>)}
          {!items.length && !busy && <tr><td colSpan={4} className="form-hint">No tags match.</td></tr>}
        </tbody>
      </table>
    </div>
    <div className="library-manager-row">
      <span className="section-meta">{total ? `${offset + 1}–${Math.min(offset + PAGE, total)} of ${total}` : "0"}</span>
      <button type="button" className="secondary-button tiny" onClick={() => void load(Math.max(0, offset - PAGE))} disabled={busy || offset === 0}>Previous</button>
      <button type="button" className="secondary-button tiny" onClick={() => void load(offset + PAGE)} disabled={busy || offset + PAGE >= total}>Next</button>
    </div>
    <form className="library-manager-editor" aria-label="Tag editor" onSubmit={(event) => { event.preventDefault(); void save(); }}>
      <h4>{form.existing ? `Edit ${form.name}` : "Add custom tag"}</h4>
      <div className="library-manager-row">
        <label>Tag<input className="studio-input" value={form.name} readOnly={form.existing} onChange={(event) => setForm((current) => ({ ...current, name: event.target.value }))} placeholder="my_character" /></label>
        <label>Category<select className="studio-select" value={form.category} onChange={(event) => setForm((current) => ({ ...current, category: event.target.value as TagCategory }))}>{TAG_CATEGORIES.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
      </div>
      <div className="library-manager-row">
        <label>Aliases<input className="studio-input" value={form.aliases} onChange={(event) => setForm((current) => ({ ...current, aliases: event.target.value }))} placeholder="comma separated" /></label>
        <label>Japanese aliases<input className="studio-input" value={form.jaAliases} onChange={(event) => setForm((current) => ({ ...current, jaAliases: event.target.value }))} placeholder="日本語の呼び名" /></label>
      </div>
      <label>Related tags<input className="studio-input" value={form.related} onChange={(event) => setForm((current) => ({ ...current, related: event.target.value }))} placeholder="blue_hair, twintails" /></label>
      <label>Description<input className="studio-input" value={form.description} onChange={(event) => setForm((current) => ({ ...current, description: event.target.value }))} /></label>
      <div className="library-manager-row">
        <button type="submit" className="primary-button" disabled={busy || !form.name.trim()}>{form.existing ? "Save tag" : "Add tag"}</button>
        {form.existing && <button type="button" className="text-button tiny" onClick={() => setForm(EMPTY_FORM)}>Cancel</button>}
      </div>
    </form>
    </>}
  </details>;
}
