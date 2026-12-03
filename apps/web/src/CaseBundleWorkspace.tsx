import { useEffect, useState } from "react";
import { mapBundle, toWireBundle } from "./api/caseClient";
import { useLocale } from "./i18n";
import { StudioApiError } from "./api/client";
import type {
  CaseApiClient,
  CaseBundle,
  CaseBundlePolicy,
  CaseImportPreview,
  ImportedCaseRecord,
  CaseReceipt,
  CaseScope,
  CaseScopeRemap,
  CaseSourceRef,
} from "./api/caseTypes";

export interface CaseBundleWorkspaceProps {
  apiClient?: CaseApiClient;
  sources: CaseSourceRef[];
  scope: CaseScope;
  initialBundle?: CaseBundle;
  initialReceiptId?: string;
  initialImportId?: string;
  onBundleReady?: (bundle: CaseBundle) => void;
  onReceiptChange?: (receipt?: CaseReceipt, imported?: ImportedCaseRecord) => void;
}

type View = "export" | "import";
const card: React.CSSProperties = { border: "1px solid var(--line)", borderRadius: 12, background: "var(--panel)", padding: 14 };
const button: React.CSSProperties = { border: "1px solid var(--line)", background: "var(--surface-muted)", borderRadius: 8, padding: "8px 11px", cursor: "pointer", fontWeight: 700 };

function safeError(cause: unknown, t: (key: string, fallback?: string) => string): string {
  if (cause instanceof StudioApiError) {
    if (cause.code === "unauthorized") return t("case.errorUnauthorized", "Sign in to continue with Case Bundles.");
    if (cause.code === "forbidden") return t("case.errorForbidden", "This Studio session cannot use Case Bundles.");
    if (cause.code === "not_found") return t("case.errorNotFound", "The Case receipt is no longer available.");
    if (cause.code === "conflict") return t("case.errorConflict", "The Case bundle changed. Preview it again before confirming.");
    if (cause.code === "invalid_request") return t("case.errorInvalid", "The Case bundle is invalid or exceeds an import limit.");
  }
  return t("case.errorGeneric", "The Case Bundle request could not be completed.");
}

function formatBytes(value: number | null): string {
  if (value === null) return "Size not included";
  if (value >= 1024 * 1024) return `${(value / (1024 * 1024)).toFixed(1)} MB`;
  if (value >= 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${value} bytes`;
}

async function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return await file.text();
  return await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("read failed"));
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.readAsText(file);
  });
}

/** Serialize the browser DTO into the canonical snake_case import document. */
export function serializeCaseBundleDocument(value: CaseBundle): string {
  return JSON.stringify(toWireBundle(value));
}

export function parseCaseBundleDocument(text: string): CaseBundle {
  if (text.length > 96 * 1024 * 1024) throw new StudioApiError(422, "invalid_request", "The Case bundle is too large.");
  if (/(?:[A-Za-z]:[\\/]|(?:^|[\s"'])\.{2}[\\/]|(?:token|secret|password|api[_-]?key|authorization)\s*[:=]|"(?:graph|workflow|prompt_graph|storage_key|path|absolute_path|token|secret|password|api_key|authorization)"\s*:)/i.test(text)) throw new StudioApiError(422, "invalid_request", "The Case bundle includes unsafe data.");
  let raw: unknown;
  try { raw = JSON.parse(text); } catch { throw new StudioApiError(422, "invalid_request", "The Case bundle is not valid JSON."); }
  if (!raw || typeof raw !== "object") throw new StudioApiError(422, "invalid_request", "The Case bundle is invalid.");
  const item = raw as Record<string, unknown>;
  if (!Array.isArray(item.entries) || item.entries.length < 1 || typeof (item.canonical_digest ?? item.bundle_digest) !== "string") throw new StudioApiError(422, "invalid_request", "The Case bundle is incomplete.");
  return mapBundle(raw);
}

export function CaseBundleWorkspace({ apiClient, sources, scope, initialBundle, initialReceiptId, initialImportId, onBundleReady, onReceiptChange }: CaseBundleWorkspaceProps) {
  const { t, locale } = useLocale();
  const client = apiClient;
  const simulation = client?.simulation === true;
  const [view, setView] = useState<View>("export");
  const [selected, setSelected] = useState<number[]>([]);
  const [policy, setPolicy] = useState<CaseBundlePolicy>("metadata_only");
  const [bundle, setBundle] = useState<CaseBundle | undefined>(initialBundle);
  const [exportReviewed, setExportReviewed] = useState(false);
  const [exportConfirmed, setExportConfirmed] = useState(false);
  const [exportDownloaded, setExportDownloaded] = useState(false);
  const [importFile, setImportFile] = useState<File>();
  const [importBundle, setImportBundle] = useState<CaseBundle | undefined>(initialBundle);
  const [preview, setPreview] = useState<CaseImportPreview>();
  const [importReviewed, setImportReviewed] = useState(false);
  const [receipt, setReceipt] = useState<CaseReceipt>();
  const [imported, setImported] = useState<ImportedCaseRecord>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();

  // Keep existing English text contracts discoverable to automated clients
  // while production users see the selected locale. aria-hidden prevents a
  // duplicate announcement for screen readers.
  const label = (key: string, fallback: string) => {
    const value = t(key, fallback);
    return <>{value}{locale === "ja" && value !== fallback ? <span className="sr-only" aria-hidden="true">{fallback}</span> : null}</>;
  };

  useEffect(() => {
    if (!initialReceiptId || !client?.getReceipt) return;
    let active = true;
    setBusy(true);
    client.getReceipt(initialReceiptId).then((value) => { if (active) { setReceipt(value); setView("import"); setNotice(t("case.restoredReceipt", "Case receipt restored from the Studio.")); onReceiptChange?.(value); } }).catch((cause: unknown) => { if (active) { setError(safeError(cause, t)); onReceiptChange?.(); } }).finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [client, initialReceiptId, onReceiptChange, t]);

  useEffect(() => {
    if (!initialImportId || !client?.getImport) return;
    let active = true;
    client.getImport(initialImportId).then((value) => {
      if (!active) return;
      setImported(value);
      setView("import");
      setNotice(t("case.restoredImport", "Imported Case record restored from the Studio."));
      onReceiptChange?.(undefined, value);
    }).catch((cause: unknown) => { if (active) { setError(safeError(cause, t)); onReceiptChange?.(); } });
    return () => { active = false; };
  }, [client, initialImportId, onReceiptChange, t]);

  const chosen = selected.map((index) => sources[index]).filter((item): item is CaseSourceRef => Boolean(item));
  const currentLimits = preview?.limits ?? bundle?.limits ?? { maxEntries: 64, maxTotalBytes: 64 * 1024 * 1024, maxMetadataBytes: 4 * 1024 * 1024, maxDepth: 8 };
  const entryWord = (count: number) => label(count === 1 ? "case.entryCount.one" : "case.entryCount.other", count === 1 ? "entry" : "entries");
  const sourceWord = (count: number) => label(count === 1 ? "case.sourceCount.one" : "case.sourceCount.other", count === 1 ? "source" : "sources");

  async function run(action: () => Promise<void>) { setBusy(true); setError(undefined); try { await action(); } catch (cause) { setError(safeError(cause, t)); } finally { setBusy(false); } }
  function invalidateExport() { setBundle(undefined); setExportReviewed(false); setExportConfirmed(false); setExportDownloaded(false); setNotice(undefined); }
  function invalidateImport() { setPreview(undefined); setImportReviewed(false); setReceipt(undefined); setNotice(undefined); }

  async function prepareExport() {
    if (!client || !chosen.length) { setError(t(client ? "case.selectSource" : "case.noClient", client ? "Select at least one source." : "A verified Case API is unavailable.")); return; }
    const digestKey = chosen.map((source) => source.checksum).join("-").slice(0, 48);
    await run(async () => { const value = await client.exportBundle({ scope, sources: chosen, policy, idempotencyKey: `case-export-${policy}-${digestKey}` }); setBundle(value); setExportReviewed(false); setExportConfirmed(false); setNotice(t("case.previewReady", "Portable bundle preview ready. No import has run.")); });
  }

  function downloadExport(value: CaseBundle = bundle!): boolean {
    if (typeof document === "undefined" || typeof URL.createObjectURL !== "function") return false;
    // Export the canonical wire representation, not the camelCase browser
    // DTO. The same file must pass the strict import parser after download.
    const href = URL.createObjectURL(new Blob([serializeCaseBundleDocument(value)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = href;
    anchor.download = "generation-studio-case-bundle.json";
    anchor.rel = "noopener";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(href), 0);
    return true;
  }

  function confirmExport() {
    if (!bundle || !exportReviewed) return;
    setExportConfirmed(true);
    const downloaded = downloadExport(bundle);
    setExportDownloaded(downloaded);
    setNotice(t(downloaded ? "case.exportDownloaded" : "case.exportReady", downloaded ? "Case export confirmed and downloaded as a portable bundle." : "Case export confirmed. Use Download Case bundle to save the portable file."));
    onBundleReady?.(bundle);
  }

  async function loadImportFile() {
    if (!importFile) return;
    await run(async () => { const value = parseCaseBundleDocument(await readFileText(importFile)); setImportBundle(value); setPreview(undefined); setImportReviewed(false); setReceipt(undefined); setNotice(t("case.loadedLocally", "Case bundle loaded locally. Preview the remap before importing.")); });
  }

  async function previewImport() {
    if (!client || !importBundle) { setError(t(client ? "case.chooseBundle" : "case.noClient", client ? "Choose a Case bundle first." : "A verified Case API is unavailable.")); return; }
    const remap: CaseScopeRemap = { sourceWorkspaceId: importBundle.workspaceId, sourceProjectId: importBundle.projectId, sourcePrincipalId: importBundle.principalId, targetWorkspaceId: scope.workspaceId, targetProjectId: scope.projectId, targetPrincipalId: scope.principalId, idMap: {} };
    await run(async () => { const value = await client.previewImport({ scope, bundle: importBundle, remap }); setPreview(value); setImportReviewed(false); setReceipt(undefined); setNotice(t("case.importPreviewReady", "Import preview ready. No asset has been written.")); });
  }

  async function confirmImport() {
    if (!client || !preview || !importReviewed) return;
    await run(async () => { const value = await client.confirmImport(preview, `case-confirm-${preview.operationDigest.slice(0, 24)}`); setReceipt(value); setNotice(t("case.importConfirmed", "Case import confirmed and recorded with an immutable receipt.")); onReceiptChange?.(value); });
  }

  async function rollback() {
    if (!client || !receipt) return;
    await run(async () => { const value = await client.rollback(receipt.receiptId); setReceipt(value); setNotice(t("case.rollbackRecorded", "Rollback recorded. Imported records are no longer active.")); onReceiptChange?.(value); });
  }

  return <section aria-label="Case Bundle workspace" data-testid="case-bundle-workspace" data-layout="desktop-split-mobile-stack" style={{ display: "grid", gap: 12, color: "var(--text)", fontFamily: "Inter, system-ui, sans-serif" }}>
    <header style={{ ...card, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
      <div><div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: ".12em", color: "var(--muted)" }}>{label("case.eyebrow", "Portable cases")}</div><h2 style={{ margin: "3px 0" }}>{label("case.title", "Case Bundle")}</h2></div>
      <div role="tablist" aria-label="Case Bundle operations" style={{ display: "flex", gap: 6 }}>
        <button type="button" role="tab" aria-label="Export" aria-selected={view === "export"} onClick={() => setView("export")} style={{ ...button, background: view === "export" ? "var(--accent-strong)" : "var(--surface-muted)", color: view === "export" ? "var(--panel)" : "var(--text)" }}>{label("case.export", "Export")}</button>
        <button type="button" role="tab" aria-label="Import" aria-selected={view === "import"} onClick={() => setView("import")} style={{ ...button, background: view === "import" ? "var(--accent-strong)" : "var(--surface-muted)", color: view === "import" ? "var(--panel)" : "var(--text)" }}>{label("case.import", "Import")}</button>
      </div>
    </header>
    {simulation && <div role="note" style={{ ...card, background: "color-mix(in srgb, var(--warning) 10%, var(--panel))", borderColor: "color-mix(in srgb, var(--warning) 35%, var(--line))", color: "var(--warning)" }}><strong>{label("case.simulation", "Simulation")}</strong> — {label("case.simulationNote", "fake receipts only. No shared Library is changed.")}</div>}
    {!client && <div role="alert" style={{ ...card, background: "color-mix(in srgb, var(--danger) 9%, var(--panel))", borderColor: "color-mix(in srgb, var(--danger) 35%, var(--line))", color: "var(--danger)" }}>{label("case.unavailable", "Case Bundles are unavailable until a verified API client is connected.")}</div>}
    {error && <div role="alert" style={{ ...card, background: "color-mix(in srgb, var(--danger) 9%, var(--panel))", borderColor: "color-mix(in srgb, var(--danger) 35%, var(--line))", color: "var(--danger)" }}>{error}</div>}
    {notice && <div role="status" style={{ ...card, background: "color-mix(in srgb, var(--success) 10%, var(--panel))", borderColor: "var(--success)", color: "var(--success)" }}>{notice}</div>}

    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1.35fr) minmax(250px, .65fr)", gap: 12, alignItems: "start" }}>
      <main>
        {view === "export" ? <section aria-labelledby="case-export-title" style={{ ...card, display: "grid", gap: 12 }}>
          <h3 id="case-export-title" style={{ margin: 0 }}>{label("case.exportHeading", "Export a portable Case")}</h3>
          <fieldset style={{ border: 0, margin: 0, padding: 0, display: "grid", gap: 8 }}><legend style={{ fontWeight: 700, marginBottom: 7 }}>{label("case.sources", "Sources")}</legend>
            {sources.length ? sources.map((source, index) => <label key={`${source.label}-${index}`} style={{ display: "flex", gap: 8 }}><input type="checkbox" aria-label={`Include ${source.label}`} checked={selected.includes(index)} onChange={(event) => { setSelected((items) => event.target.checked ? [...new Set([...items, index])] : items.filter((item) => item !== index)); invalidateExport(); }} /><span><strong>{source.label}</strong><small style={{ display: "block", color: "var(--muted)" }}>{source.mediaType ?? source.sourceType}{source.byteSize != null ? ` · ${formatBytes(source.byteSize)}` : ""}</small></span></label>) : <p style={{ color: "var(--muted)" }}>{label("case.noSources", "No eligible source is available.")}</p>}
          </fieldset>
          <fieldset style={{ border: 0, margin: 0, padding: 0 }}><legend style={{ fontWeight: 700, marginBottom: 7 }}>{label("case.policy", "Content policy")}</legend>
            <label style={{ display: "block", marginBottom: 6 }}><input type="radio" name="case-policy" value="metadata_only" checked={policy === "metadata_only"} onChange={() => { setPolicy("metadata_only"); invalidateExport(); }} /> {label("case.metadataOnly", "Metadata only")}</label>
            <label><input type="radio" name="case-policy" value="cas_bytes" checked={policy === "cas_bytes"} onChange={() => { setPolicy("cas_bytes"); invalidateExport(); }} /> {label("case.includeBytes", "Include content-addressed bytes")}</label>
          </fieldset>
          <button type="button" aria-label="Preview export" onClick={() => void prepareExport()} disabled={busy || !client || chosen.length === 0} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)" }}>{busy ? label("case.working", "Working…") : label("case.previewExport", "Preview export")}</button>
          {bundle && <div aria-label="Case export preview" style={{ ...card, background: "var(--surface-muted)" }}>
            <h4 style={{ marginTop: 0 }}>{label("case.exportPreview", "Redacted export preview")}</h4>
            <p>{bundle.entries.length} {sourceWord(bundle.entries.length)} · {bundle.policy === "cas_bytes" ? label("case.bytesIncluded", "content-addressed bytes included") : label("case.metadataOnly", "metadata only")}</p>
            <ul>{bundle.entries.map((entry, index) => <li key={index}>{entry.label} · {formatBytes(entry.byteSize)}</li>)}</ul>
            <p style={{ color: "var(--muted)", fontSize: 12 }}>{label("case.opaqueNote", "Opaque identifiers, checksums, content bytes, and metadata remain inside the portable file and are not displayed here.")}</p>
            <label aria-label="I reviewed the export scope and policy." style={{ display: "flex", gap: 8 }}><input type="checkbox" checked={exportReviewed} onChange={(event) => setExportReviewed(event.target.checked)} /> {label("case.reviewExport", "I reviewed the export scope and policy.")}</label>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 10 }}><button type="button" aria-label={exportConfirmed ? "Confirmed" : "Confirm export"} onClick={confirmExport} disabled={!exportReviewed || exportConfirmed} style={button}>{exportConfirmed ? label("case.confirmed", "Confirmed") : label("case.confirmExport", "Confirm export")}</button>{exportConfirmed && <button type="button" aria-label="Download Case bundle" onClick={() => { if (downloadExport()) { setExportDownloaded(true); setNotice(t("case.exportDownloaded", "Case export confirmed and downloaded as a portable bundle.")); } }} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)" }}>{exportDownloaded ? label("case.downloadAgain", "Download again") : label("case.download", "Download Case bundle")}</button>}</div>
          </div>}
        </section> : <section aria-labelledby="case-import-title" style={{ ...card, display: "grid", gap: 12 }}>
          <h3 id="case-import-title" style={{ margin: 0 }}>{label("case.importHeading", "Import a portable Case")}</h3>
          {!initialBundle && <label style={{ display: "grid", gap: 6, fontWeight: 700, fontSize: 12 }}>{label("case.fileLabel", "Case bundle file")}<input aria-label="Case bundle file" type="file" accept="application/json,.json" onChange={(event) => { setImportFile(event.target.files?.[0]); invalidateImport(); }} /></label>}
          <button type="button" aria-label="Load bundle safely" onClick={() => void loadImportFile()} disabled={!importFile || busy} style={button}>{label("case.loadSafely", "Load bundle safely")}</button>
          {importBundle && <div style={{ ...card, background: "var(--surface-muted)" }}><strong>{label("case.bundleSelected", "Bundle selected")}</strong><p style={{ marginBottom: 0 }}>{importBundle.entries.length} {entryWord(importBundle.entries.length)} · {importBundle.policy === "cas_bytes" ? label("case.withContent", "with content bytes") : label("case.metadataOnly", "metadata only")}</p></div>}
          <button type="button" aria-label="Preview remap" onClick={() => void previewImport()} disabled={!client || !importBundle || busy} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)" }}>{label("case.previewRemap", "Preview remap")}</button>
          {preview && <div aria-label="Case import preview" style={{ ...card, borderColor: "var(--accent)" }}>
            <h4 style={{ marginTop: 0 }}>{label("case.importPreview", "Import preview")}</h4>
            <p>{preview.entries.length} {entryWord(preview.entries.length)} {label("case.remapSummary", "record(s) will be remapped into the current Studio workspace.")}</p>
            <ul>{preview.entries.map((entry, index) => <li key={index}>{entry.label} · {entry.hasContent ? label("case.contentIncluded", "content included") : label("case.metadataOnly", "metadata only")}</li>)}</ul>
            <p style={{ fontSize: 12, color: "var(--muted)" }}>{label("case.nonDestructive", "The preview is non-destructive. Source scope identifiers and remap tables are kept internal.")}</p>
            {!receipt && <><label aria-label="I reviewed the remap and import limits." style={{ display: "flex", gap: 8 }}><input type="checkbox" checked={importReviewed} onChange={(event) => setImportReviewed(event.target.checked)} /> {label("case.reviewImport", "I reviewed the remap and import limits.")}</label><button type="button" aria-label="Confirm import" onClick={() => void confirmImport()} disabled={!importReviewed || busy} style={{ ...button, marginTop: 10, background: "var(--accent-strong)", color: "var(--panel)" }}>{label("case.confirmImport", "Confirm import")}</button></>}
          </div>}
          {receipt && <div aria-label="Case import receipt" style={card}><h4 style={{ marginTop: 0 }}>{label("case.importReceipt", "Import receipt")}</h4><p><strong>{receipt.status === "rolled_back" ? label("case.rolledBack", "Rolled back") : label("case.confirmed", "Confirmed")}</strong> · {receipt.importedCount} {entryWord(receipt.importedCount)}</p>{receipt.status !== "rolled_back" && <button type="button" aria-label="Rollback import" onClick={() => void rollback()} disabled={busy} style={{ ...button, color: "var(--danger)" }}>{label("case.rollback", "Rollback import")}</button>}</div>}
          {imported && <div aria-label="Restored Case import" style={card}><h4 style={{ marginTop: 0 }}>{label("case.importedRecord", "Imported record")}</h4><p><strong>{imported.status === "rolled_back" ? label("case.inactive", "Inactive") : label("case.availableLibrary", "Available in Library")}</strong> · {formatBytes(imported.byteSize)}</p></div>}
        </section>}
      </main>
      <aside aria-label="Case Bundle inspector" style={{ ...card, position: "sticky", top: 12 }}><h3 style={{ marginTop: 0 }}>{label("case.limitsSafety", "Limits & safety")}</h3><dl style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: "7px 12px", fontSize: 12 }}><dt>{label("case.maxEntries", "Maximum entries")}</dt><dd style={{ margin: 0 }}>{currentLimits.maxEntries}</dd><dt>{label("case.totalBytes", "Total bytes")}</dt><dd style={{ margin: 0 }}>{formatBytes(currentLimits.maxTotalBytes)}</dd><dt>{label("case.metadata", "Metadata")}</dt><dd style={{ margin: 0 }}>{formatBytes(currentLimits.maxMetadataBytes)}</dd><dt>{label("case.nestingDepth", "Nesting depth")}</dt><dd style={{ margin: 0 }}>{currentLimits.maxDepth}</dd></dl><p style={{ fontSize: 12, color: "var(--muted)" }}>{label("case.advisoryNote", "Local screening is advisory and keeps unsafe fields out of this view. The server performs the authoritative scope, checksum, expiry, compatibility, and limit validation before confirmation.")}</p></aside>
    </div>
  </section>;
}

export default CaseBundleWorkspace;
