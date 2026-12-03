import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { InlineHelp } from "./components/ui";
import {
  createHttpH3LoraPresetClient,
  H3LoraPresetError,
} from "./api/h3LoraPresetClient";
import type {
  H3LoraCatalog,
  H3LoraCatalogCombinationCandidate,
  H3LoraCatalogLoraCandidate,
  H3LoraOption,
  H3LoraPreset,
  H3LoraPresetClient,
  H3LoraRecommendationImport,
  H3LoraSelection,
} from "./api/h3LoraPresetClient";
import type { AuthTransport } from "./api/auth";

export interface H3LoraPresetsProps {
  /** Current H3 selection owned by the surrounding Video form. */
  currentSelection: readonly H3LoraSelection[];
  /** Current live H3 options, projected by the surrounding Video capability. */
  options: readonly H3LoraOption[];
  /** Apply remains an explicit host action; this component does not edit Video state. */
  onApply: (selection: H3LoraSelection[], preset?: H3LoraPreset) => void | Promise<void>;
  /** Return a server-created catalog recommendation pin to the host form. */
  onRecommendationImported?: (result: H3LoraRecommendationImport) => void | Promise<void>;
  /** Optional test/integration client. The default uses the shared auth transport. */
  client?: H3LoraPresetClient;
  auth?: AuthTransport;
  className?: string;
}

const emptySelection: H3LoraSelection[] = [];

function optionLabel(options: readonly H3LoraOption[], adapterId: string): string {
  return options.find((item) => item.id === adapterId)?.label ?? "Unavailable H3 LoRA";
}

function selectionSummary(selection: readonly H3LoraSelection[], options: readonly H3LoraOption[]): string {
  if (!selection.length) return "No H3 LoRA selected";
  return selection.map((item) => `${optionLabel(options, item.adapterId)} · ${item.strength}`).join(", ");
}

function selectionKey(selection: readonly H3LoraSelection[]): string {
  return selection.map((item) => `${item.adapterId}:${item.strength}`).join("|");
}

function optionsKey(options: readonly H3LoraOption[]): string {
  return options.map((item) => `${item.id}:${item.label}`).join("|");
}

function errorMessage(error: unknown): string {
  if (error instanceof H3LoraPresetError) return error.message;
  return "H3 LoRA presets could not be loaded. Try again.";
}

/**
 * Save and apply user-owned H3 LoRA combinations for a normal Video host.
 *
 * The surrounding Video form owns the selection and runtime options. This
 * component owns only the named preset list and calls ``onApply`` after the
 * server has revalidated the live inventory.
 */
export function H3LoraPresets({ currentSelection, options, onApply, onRecommendationImported, client, auth, className }: H3LoraPresetsProps) {
  const apiClient = useMemo(() => client ?? createHttpH3LoraPresetClient({ auth }), [auth, client]);
  const [presets, setPresets] = useState<H3LoraPreset[]>([]);
  const [catalog, setCatalog] = useState<H3LoraCatalog>();
  const [inventoryAvailable, setInventoryAvailable] = useState(true);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const requestEpoch = useRef(0);
  const contextRef = useRef({ client: apiClient, selection: selectionKey(currentSelection), options: optionsKey(options) });
  contextRef.current = { client: apiClient, selection: selectionKey(currentSelection), options: optionsKey(options) };

  const refresh = useCallback(async () => {
    const epoch = ++requestEpoch.current;
    setBusy(true);
    setError(undefined);
    try {
      const result = await apiClient.list();
      if (epoch !== requestEpoch.current) return;
      setPresets(result.items);
      setInventoryAvailable(result.inventoryAvailable);
      if (apiClient.listCatalog) {
        try {
          const nextCatalog = await apiClient.listCatalog();
          if (epoch === requestEpoch.current) setCatalog(nextCatalog);
        } catch (reason) {
          if (epoch === requestEpoch.current) setError(errorMessage(reason));
        }
      } else {
        setCatalog(undefined);
      }
    } catch (reason) {
      if (epoch !== requestEpoch.current) return;
      setError(errorMessage(reason));
    } finally {
      if (epoch === requestEpoch.current) setBusy(false);
    }
  }, [apiClient]);

  useEffect(() => {
    // A scope/client change invalidates the previous list immediately. The
    // epoch below also prevents the old request from restoring it later.
    setPresets([]);
    setCatalog(undefined);
    void refresh();
    return () => { requestEpoch.current += 1; };
  }, [refresh]);

  async function saveCurrent() {
    if (!name.trim() || currentSelection.length === 0) return;
    const epoch = ++requestEpoch.current;
    const context = contextRef.current;
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const saved = await apiClient.save({ name: name.trim(), description, loras: currentSelection.map((item) => ({ ...item })) });
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client || contextRef.current.selection !== context.selection || contextRef.current.options !== context.options) return;
      setPresets((items) => items.some((item) => item.presetId === saved.presetId)
        ? items.map((item) => item.presetId === saved.presetId ? saved : item)
        : [...items, saved]);
      setName("");
      setDescription("");
      setNotice(`Saved H3 LoRA combination “${saved.name}”.`);
    } catch (reason) {
      if (epoch !== requestEpoch.current) return;
      setError(errorMessage(reason));
    } finally {
      if (epoch === requestEpoch.current) setBusy(false);
    }
  }

  async function applyPreset(preset: H3LoraPreset) {
    const epoch = ++requestEpoch.current;
    const context = contextRef.current;
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      const applied = await apiClient.apply(preset.presetId);
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client || contextRef.current.selection !== context.selection || contextRef.current.options !== context.options) return;
      await onApply(applied.loras, applied);
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client || contextRef.current.selection !== context.selection || contextRef.current.options !== context.options) return;
      setNotice(`Applied H3 LoRA combination “${applied.name}”.`);
      setPresets((items) => items.map((item) => item.presetId === applied.presetId ? applied : item));
    } catch (reason) {
      if (epoch !== requestEpoch.current) return;
      setError(errorMessage(reason));
    } finally {
      if (epoch === requestEpoch.current) setBusy(false);
    }
  }

  async function importRecommendation(candidate: H3LoraCatalogLoraCandidate) {
    if (!apiClient.importCatalogRecommendation) return;
    const epoch = ++requestEpoch.current;
    const context = contextRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const imported = await apiClient.importCatalogRecommendation(candidate.candidateId);
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client) return;
      await onRecommendationImported?.(imported);
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client) return;
      setNotice(`Imported configured recommendation “${candidate.label}” as a Preset revision.`);
    } catch (reason) {
      if (epoch === requestEpoch.current) setError(errorMessage(reason));
    } finally {
      if (epoch === requestEpoch.current) setBusy(false);
    }
  }

  async function importCombination(candidate: H3LoraCatalogCombinationCandidate) {
    if (!apiClient.importCatalogCombination) return;
    const epoch = ++requestEpoch.current;
    const context = contextRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const imported = await apiClient.importCatalogCombination(candidate.candidateId);
      if (epoch !== requestEpoch.current || contextRef.current.client !== context.client) return;
      setPresets((items) => items.some((item) => item.presetId === imported.presetId) ? items.map((item) => item.presetId === imported.presetId ? imported : item) : [...items, imported]);
      setNotice(`Imported configured combination “${candidate.label}”.`);
    } catch (reason) {
      if (epoch === requestEpoch.current) setError(errorMessage(reason));
    } finally {
      if (epoch === requestEpoch.current) setBusy(false);
    }
  }

  const currentSummary = useMemo(() => selectionSummary(currentSelection, options), [currentSelection, options]);
  const rootClassName = className ?? "h3-lora-presets panel-card";

  return (
    <section className={rootClassName} aria-label="H3 LoRA combinations">
      <header className="section-heading">
        <div>
          <p className="eyebrow">H3 / LORA RECIPES</p>
          <h2>Saved H3 LoRA combinations <InlineHelp label="Saved H3 LoRA combinations"><p>Save the current H3 LoRA selection and each user-chosen strength as a named Video recipe.</p><p>This is a user recipe, not a trigger or publisher recommendation. Recommended prompts and strengths are never stored here.</p></InlineHelp></h2>
        </div>
        <button type="button" className="text-button" onClick={() => void refresh()} disabled={busy}>Refresh</button>
      </header>

      {error ? <p role="alert" className="form-error">{error}</p> : null}
      {notice ? <p role="status" className="form-hint">{notice}</p> : null}

      <div className="h3-lora-presets__current">
        <p className="eyebrow">CURRENT VIDEO SELECTION</p>
        <p>{currentSummary}</p>
      </div>
      {!inventoryAvailable ? <p className="form-hint" role="status">Live H3 inventory is unavailable. Saved combinations remain visible and will be rechecked before applying.</p> : null}

      {catalog ? <section className="h3-lora-presets__catalog" aria-label="Configured H3 LoRA catalog">
        <div className="section-heading"><div><p className="eyebrow">CONFIGURED CATALOG</p><h3>Configured H3 candidates <InlineHelp label="Configured H3 candidates"><p>These entries come from the checked-in H3 notes and are resolved against the current live inventory by exact basename or stem.</p><p>{catalog.origin}. Import does not claim publisher verification.</p>{catalog.templates.length > 0 ? <p>{catalog.templates.length} configured prompt template{catalog.templates.length === 1 ? "" : "s"} were parsed from the source.</p> : null}</InlineHelp></h3></div><span className="section-meta">{catalog.loras.length + catalog.combinations.length} candidates</span></div>
        {!catalog.available ? <p className="form-hint" role="status">Configured H3 catalog data is unavailable. No candidates were imported.</p> : null}
        {catalog.loras.length > 0 ? <ul>{catalog.loras.map((candidate) => <li key={candidate.candidateId} className="h3-lora-presets__row"><div><strong>{candidate.label}</strong><small>{candidate.status === "available" ? `Strength ${candidate.strength ?? "—"}` : "Unavailable"}</small>{candidate.trigger || candidate.notes || candidate.origin ? <InlineHelp label={`${candidate.label} recommendation details`}><p>{candidate.trigger ? `Trigger: ${candidate.trigger}` : "Trigger: Not provided"}</p><p>{candidate.notes ? `Notes: ${candidate.notes}` : "Notes: Not provided"}</p><p>{candidate.origin}</p></InlineHelp> : null}{candidate.reason ? <p className="form-error">{candidate.reason}</p> : null}</div><button type="button" className="secondary-button" onClick={() => void importRecommendation(candidate)} disabled={busy || candidate.status !== "available" || !apiClient.importCatalogRecommendation}>Import recommendation</button></li>)}</ul> : null}
        {catalog.combinations.length > 0 ? <ul>{catalog.combinations.map((candidate) => <li key={candidate.candidateId} className="h3-lora-presets__row"><div><strong>{candidate.label}</strong><small>{candidate.loras.length > 0 ? candidate.loras.map((item) => `${optionLabel(options, item.adapterId)} · Strength ${item.strength}`).join(", ") : "Configured combination"}</small>{candidate.use || candidate.origin ? <InlineHelp label={`${candidate.label} combination details`}><p>{candidate.use ? `Use: ${candidate.use}` : "Use: Configured combination"}</p><p>{candidate.origin}</p></InlineHelp> : null}{candidate.status !== "available" ? <p className="form-error">Unavailable: {candidate.reason ?? "one or more members are unavailable"}</p> : null}</div><button type="button" className="secondary-button" onClick={() => void importCombination(candidate)} disabled={busy || candidate.status !== "available" || !apiClient.importCatalogCombination}>Import combination</button></li>)}</ul> : null}
      </section> : null}

      <form className="h3-lora-presets__save" onSubmit={(event) => { event.preventDefault(); void saveCurrent(); }}>
        <label>Name<input aria-label="H3 LoRA combination name" value={name} onChange={(event) => setName(event.target.value)} maxLength={160} placeholder="Name this combination" /></label>
        <label>Description (optional)<textarea aria-label="H3 LoRA combination description" value={description} onChange={(event) => setDescription(event.target.value)} maxLength={500} rows={2} /></label>
        <button type="submit" className="secondary-button" disabled={busy || !name.trim() || currentSelection.length === 0}>Save current combination</button>
      </form>

      <div className="h3-lora-presets__library" aria-live="polite">
        {busy && presets.length === 0 ? <p className="form-hint">Loading saved H3 LoRA combinations…</p> : null}
        {!busy && presets.length === 0 ? <p className="form-hint">No H3 LoRA combinations saved yet.</p> : null}
        {presets.length > 0 ? <ul>
          {presets.map((preset) => <li key={`${preset.presetId}:${preset.revision}`} className="h3-lora-presets__row">
            <div>
              <strong>{preset.name}</strong>
              {preset.description ? <small>{preset.description}</small> : null}
              <small>{preset.loras.map((item) => `${optionLabel(options, item.adapterId)} · ${item.strength}`).join(", ")}</small>
              {preset.stale ? <p className="form-error" role="alert">Unavailable in the current H3 inventory. This saved recipe was kept.</p> : null}
              {!preset.inventoryAvailable ? <p className="form-hint">Live H3 inventory is unavailable; refresh before applying.</p> : null}
            </div>
            <button type="button" className="secondary-button" onClick={() => void applyPreset(preset)} disabled={busy || preset.stale || !preset.inventoryAvailable}>Apply</button>
          </li>)}
        </ul> : null}
      </div>
    </section>
  );
}

export default H3LoraPresets;

export { emptySelection, optionLabel, selectionSummary };
