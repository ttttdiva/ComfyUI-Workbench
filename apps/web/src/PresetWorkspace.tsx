import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { createHttpPresetApiClient, parsePresetImport, presetInputFromExport, serializePresetExport } from "./api/presetClient";
import type { PresetApiClient, PresetInput, PresetPatch, PresetRevision, PresetStack, ResolvedPreset, PresetImportPreview } from "./api/presetTypes";
import { InlineHelp } from "./components/ui";

export interface PresetWorkspaceProps {
  client?: PresetApiClient;
  className?: string;
  /** App-owned ordered preset stack.  When omitted the workspace keeps a local stack for compatibility. */
  activePresetIds?: readonly string[];
  onPresetStackChange?: (presetIds: string[]) => void;
  /** Called after a user presses Use, before navigation is performed by the host. */
  onUsePreset?: (preset: PresetRevision) => void | Promise<void>;
  onResolvedPreset?: (resolved: ResolvedPreset) => void;
}

const emptyInput: PresetInput = {
  name: "New preset",
  description: "",
  prompt: "",
  imageSettings: {},
  generationSettings: {},
  attachments: [],
  modelId: null,
  modelFamily: null,
  metadata: {},
};

function triggerDownload(filename: string, body: string): void {
  if (typeof document === "undefined" || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") return;
  const url = URL.createObjectURL(new Blob([body], { type: "application/json" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(reader.error ?? new Error("Unable to read file"));
    reader.readAsText(file);
  });
}

/**
 * Generation Preset manager.  Values shown here are semantic labels only;
 * opaque ids remain in callbacks and server requests and are never rendered.
 */
export function PresetWorkspace({ client = createHttpPresetApiClient(), className, activePresetIds, onPresetStackChange, onUsePreset, onResolvedPreset }: PresetWorkspaceProps) {
  const [presets, setPresets] = useState<PresetRevision[]>([]);
  const [localSelected, setLocalSelected] = useState<string[]>(() => [...(activePresetIds ?? [])]);
  const [localOverride, setLocalOverride] = useState<Record<string, unknown>>({});
  const [draft, setDraft] = useState<PresetInput>(emptyInput);
  const [query, setQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string>();
  const [resolved, setResolved] = useState<ResolvedPreset>();
  const [importPreview, setImportPreview] = useState<PresetImportPreview>();
  const [importConflicts, setImportConflicts] = useState<string[]>([]);
  const importInputRef = useRef<HTMLInputElement>(null);

  const selected = useMemo(() => activePresetIds === undefined ? localSelected : [...activePresetIds], [activePresetIds, localSelected]);
  const setSelected = useCallback((update: string[] | ((current: string[]) => string[])) => {
    const next = typeof update === "function" ? update(selected) : update;
    if (activePresetIds === undefined) setLocalSelected(next);
    onPresetStackChange?.([...next]);
  }, [activePresetIds, onPresetStackChange, selected]);

  const refresh = useCallback(async () => {
    setBusy(true); setError(null);
    try { setPresets((await client.list()).items); }
    catch { setError("Unable to load generation presets."); }
    finally { setBusy(false); }
  }, [client]);
  useEffect(() => { void refresh(); }, [refresh]);

  // Keep an uncontrolled stack in sync when the host starts supplying one
  // after hydration (without changing the old standalone behavior).
  useEffect(() => {
    if (activePresetIds !== undefined) setLocalSelected([...activePresetIds]);
  }, [activePresetIds]);

  const filteredPresets = useMemo(() => {
    const normalized = query.trim().toLocaleLowerCase();
    if (!normalized) return presets;
    return presets.filter((item) => `${item.name} ${item.description} ${item.modelFamily ?? ""}`.toLocaleLowerCase().includes(normalized));
  }, [presets, query]);
  const stack: PresetStack = useMemo(() => ({ presetIds: selected, localOverride }), [localOverride, selected]);

  async function create() {
    setBusy(true); setError(null); setNotice(undefined);
    try {
      const created = await client.create(draft);
      setPresets((items) => [...items, created]);
      setSelected((items) => [...items, created.presetId]);
      setDraft({ ...emptyInput, imageSettings: {}, generationSettings: {}, attachments: [], metadata: {} });
      setNotice("Generation preset saved.");
    } catch { setError("Unable to create generation preset."); }
    finally { setBusy(false); }
  }

  async function rename(item: PresetRevision) {
    const name = window.prompt("Preset name", item.name)?.trim();
    if (!name || name === item.name) return;
    setBusy(true); setError(null);
    try {
      const patch: PresetPatch = { name };
      const updated = await client.patch(item.presetId, patch, item.revision);
      setPresets((items) => items.map((entry) => entry.presetId === updated.presetId ? updated : entry));
    } catch { setError("Unable to update generation preset."); }
    finally { setBusy(false); }
  }

  async function remove(item: PresetRevision) {
    setBusy(true); setError(null);
    try {
      await client.remove(item.presetId);
      setPresets((items) => items.filter((entry) => entry.presetId !== item.presetId));
      setSelected((items) => items.filter((id) => id !== item.presetId));
      setNotice("Generation preset deleted.");
    } catch { setError("Unable to delete generation preset."); }
    finally { setBusy(false); }
  }

  async function resolveStack() {
    if (!selected.length) return;
    setBusy(true); setError(null); setNotice(undefined);
    try {
      const value = await client.resolve(stack);
      setResolved(value); onResolvedPreset?.(value); setNotice("Preset stack resolved.");
    } catch { setError("Unable to resolve the active preset stack."); }
    finally { setBusy(false); }
  }

  function applyPreset(item: PresetRevision) {
    setSelected((items) => items.includes(item.presetId) ? items : [...items, item.presetId]);
    void onUsePreset?.(item);
  }

  function removeLayer(id: string) { setSelected((items) => { const index = items.indexOf(id); return index < 0 ? items : [...items.slice(0, index), ...items.slice(index + 1)]; }); }
  function moveLayer(index: number, direction: -1 | 1) {
    setSelected((items) => {
      const target = index + direction;
      if (index < 0 || target < 0 || target >= items.length) return items;
      const next = [...items]; [next[index], next[target]] = [next[target], next[index]]; return next;
    });
  }

  function exportPresets() {
    if (!presets.length) { setNotice("There are no generation presets to export."); return; }
    triggerDownload("generation-presets.json", serializePresetExport(presets));
    setNotice("Generation presets exported.");
  }

  async function readImport(file: File | undefined) {
    if (!file) return;
    setError(null); setNotice(undefined);
    try {
      const preview = parsePresetImport(await readFileText(file));
      const existing = new Set(presets.map((item) => item.name.trim().toLocaleLowerCase()));
      const conflicts = preview.items.filter((item) => existing.has(item.name.trim().toLocaleLowerCase())).map((item) => item.name);
      setImportConflicts(conflicts);
      setImportPreview({ ...preview, warnings: [...preview.warnings, ...conflicts] });
    }
    catch { setImportConflicts([]); setImportPreview({ valid: false, items: [], errors: ["Unable to read the import file."], warnings: [] }); }
    finally { if (importInputRef.current) importInputRef.current.value = ""; }
  }

  async function commitImport() {
    if (!importPreview?.valid || !importPreview.items.length || importConflicts.length) return;
    setBusy(true); setError(null);
    const created: PresetRevision[] = [];
    try {
      for (const item of importPreview.items) created.push(await client.create(presetInputFromExport(item)));
      setPresets((items) => [...items, ...created]);
       setImportPreview(undefined); setImportConflicts([]);
      setNotice(`${created.length} generation preset${created.length === 1 ? "" : "s"} imported.`);
    } catch {
      for (const item of created.reverse()) {
        try { await client.remove(item.presetId); } catch { /* best-effort rollback; keep the error visible */ }
      }
      setError("Import could not be completed; existing presets were not overwritten.");
    }
    finally { setBusy(false); }
  }

  return (
    <section className={className ?? "preset-workspace"} aria-label="Generation Presets">
      <header className="preset-workspace__header">
        <div><p className="eyebrow">LIBRARY / PRESETS</p><h2>Generation Presets <InlineHelp label="Generation Presets">Save prompt, model, generation settings, and safe references as reviewable layers.</InlineHelp></h2></div>
        <div className="preset-workspace__actions"><button type="button" onClick={() => void refresh()} disabled={busy}>Refresh</button><button type="button" onClick={exportPresets} disabled={busy || !presets.length}>Export</button><button type="button" onClick={() => importInputRef.current?.click()} disabled={busy}>Import</button><input ref={importInputRef} type="file" accept="application/json,.json" className="sr-only" onChange={(event) => void readImport(event.target.files?.[0])} /></div>
      </header>
      {error ? <p role="alert" className="preset-workspace__error">{error}</p> : null}
      {notice ? <p role="status" className="preset-workspace__notice">{notice}</p> : null}
      {importPreview && <section className="preset-import-preview panel-card" aria-label="Preset import preview"><h3>Import preview</h3>{importPreview.errors.map((item) => <p className="form-error" role="alert" key={item}>{item}</p>)}{importPreview.warnings.map((item) => <p className="form-hint" key={item}>{item}</p>)}{importConflicts.length > 0 && <div className="preset-import-conflicts" role="alert"><p>Existing preset names need an explicit conflict choice before import.</p><button type="button" onClick={() => { setImportPreview((current) => current ? { ...current, items: current.items.map((item) => importConflicts.includes(item.name) ? { ...item, name: `${item.name} (imported)` } : item) } : current); setImportConflicts([]); }}>Rename</button><button type="button" onClick={() => { setImportPreview((current) => current ? { ...current, items: current.items.filter((item) => !importConflicts.includes(item.name)) } : current); setImportConflicts([]); }}>Skip</button></div>}{importPreview.items.length > 0 && <ul>{importPreview.items.map((item) => <li key={`${item.name}-${item.description ?? ""}`}>{item.name}{item.description ? ` · ${item.description}` : ""}</li>)}</ul>}<div className="preset-import-preview__actions"><button type="button" onClick={() => { setImportPreview(undefined); setImportConflicts([]); }}>Cancel</button><button type="button" onClick={() => void commitImport()} disabled={!importPreview.valid || !importPreview.items.length || Boolean(importConflicts.length) || busy}>Import presets</button></div></section>}
      <label className="library-search"><span>Search generation presets</span><input type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search name, description, or model" aria-label="Search generation presets" /></label>
      <div className="preset-workspace__body">
        <div className="preset-workspace__library"><div className="section-heading"><div><h3>Saved presets <InlineHelp label="Saved presets">Use a preset to add it to the active Create stack.</InlineHelp></h3></div><span className="section-meta">{filteredPresets.length} item{filteredPresets.length === 1 ? "" : "s"}</span></div>{filteredPresets.length === 0 && !busy ? <p>No generation presets yet.</p> : null}<ul>{filteredPresets.map((item) => { const active = selected.includes(item.presetId); return <li key={item.presetId}><span><strong>{item.name}</strong>{item.description ? <small>{item.description}</small> : null}<small>Revision {item.revision}{item.modelFamily ? ` · ${item.modelFamily}` : ""}</small></span><span className="preset-row-actions"><button type="button" onClick={() => applyPreset(item)} disabled={busy || active}>{active ? "In stack" : "Use"}</button><button type="button" onClick={() => void rename(item)} disabled={busy}>Rename</button><button type="button" onClick={() => void remove(item)} disabled={busy}>Delete</button></span></li>; })}</ul></div>
        <div className="preset-workspace__stack"><div className="section-heading"><div><h3>Active stack <InlineHelp label="Active stack">Layers resolve left to right; later values win, then current Create edits.</InlineHelp></h3></div><span className="section-meta">{selected.length} layer{selected.length === 1 ? "" : "s"}</span></div>{selected.length === 0 ? <p>Select a preset from Saved presets.</p> : <ol>{selected.map((id, index) => { const item = presets.find((entry) => entry.presetId === id); const label = item?.name ?? "Preset"; return <li key={`${id}-${index}`}><span>{label}{item ? <small>Revision {item.revision}</small> : null}</span><span className="preset-row-actions"><button type="button" aria-label={`Move ${label} up`} onClick={() => moveLayer(index, -1)} disabled={index === 0}>↑</button><button type="button" aria-label={`Move ${label} down`} onClick={() => moveLayer(index, 1)} disabled={index === selected.length - 1}>↓</button><button type="button" aria-label={`Remove ${label}`} onClick={() => removeLayer(id)}>Remove</button></span></li>; })}</ol>}
          <label>Local override<textarea aria-label="Local override" value={JSON.stringify(localOverride, null, 2)} onChange={(event) => { try { const parsed = JSON.parse(event.target.value); if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) setLocalOverride(parsed); } catch { /* keep last valid override */ } }} /></label>
          <button type="button" onClick={() => void resolveStack()} disabled={busy || selected.length === 0}>Preview resolved stack</button>{resolved && <p role="status" className="form-hint">Resolved {resolved.layers.length} layer{resolved.layers.length === 1 ? "" : "s"}; review the effective values in Create before generating.</p>}
        </div>
        <form className="preset-workspace__create" onSubmit={(event) => { event.preventDefault(); void create(); }}><h3>Create generation preset <InlineHelp label="Create generation preset">For the current Create settings, use “Save as preset” there to avoid re-entering fields.</InlineHelp></h3><label>Name<input value={draft.name} onChange={(event) => setDraft({ ...draft, name: event.target.value })} /></label><label>Description (optional)<textarea value={draft.description} onChange={(event) => setDraft({ ...draft, description: event.target.value })} rows={2} /></label><label>Prompt<textarea value={typeof draft.prompt === "string" ? draft.prompt : JSON.stringify(draft.prompt)} onChange={(event) => setDraft({ ...draft, prompt: event.target.value })} /></label><button type="submit" disabled={busy || !draft.name.trim()}>Save preset</button></form>
      </div>
    </section>
  );
}

export default PresetWorkspace;
