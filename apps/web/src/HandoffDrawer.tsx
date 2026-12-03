import { useEffect, useState } from "react";
import { StudioApiError } from "./api/client";
import { handoffDigest } from "./api/handoffClient";
import { useLocale } from "./i18n";
import type {
  HandoffApiClient,
  HandoffCommand,
  HandoffImportRecord,
  HandoffPreview,
  HandoffReceipt,
  HandoffReturnMode,
  HandoffScope,
  HandoffSource,
} from "./api/handoffTypes";

export interface HandoffDrawerProps {
  apiClient?: HandoffApiClient;
  sources: HandoffSource[];
  scope: HandoffScope;
  open?: boolean;
  isOpen?: boolean;
  onClose?: () => void;
  onReceiptChange?: (receipt?: HandoffReceipt, imported?: HandoffImportRecord) => void;
  initialReceiptId?: string;
  initialImportId?: string;
}

const card: React.CSSProperties = { border: "1px solid var(--line)", borderRadius: 12, background: "var(--panel)", padding: 14 };
const button: React.CSSProperties = { border: "1px solid var(--line)", background: "var(--surface-muted)", borderRadius: 8, padding: "8px 11px", cursor: "pointer", fontWeight: 700 };
const field: React.CSSProperties = { display: "grid", gap: 5, fontSize: 12, fontWeight: 700 };
const inputStyle: React.CSSProperties = { border: "1px solid var(--line)", borderRadius: 8, padding: 9, font: "inherit" };

function safeError(cause: unknown, t: (key: string, fallback?: string) => string): string {
  if (cause instanceof StudioApiError) {
    if (cause.code === "unauthorized") return t("handoff.errorUnauthorized", "Sign in to continue the handoff.");
    if (cause.code === "forbidden") return t("handoff.errorForbidden", "This Studio session cannot use handoff.");
    if (cause.code === "not_found") return t("handoff.errorNotFound", "The handoff receipt is no longer available.");
    if (cause.code === "conflict") return t("handoff.errorConflict", "The handoff changed. Reload the receipt before continuing.");
    if (cause.code === "invalid_request") return t("handoff.errorInvalid", "Review the semantic handoff fields and try again.");
  }
  return t("handoff.errorGeneric", "The handoff request could not be completed.");
}

function terms(value: string): string[] {
  return value.split(/[,\n]/).map((item) => item.trim()).filter(Boolean).slice(0, 32);
}

function returnModeLabel(value: HandoffReturnMode, t: (key: string, fallback?: string) => string): string {
  return value === "redirect" ? t("handoff.redirect", "Redirect") : value === "sse" ? t("handoff.liveEventStream", "Live event stream") : t("handoff.jsonReceipt", "JSON receipt");
}

export function HandoffDrawer({ apiClient, sources, scope, open, isOpen, onClose, onReceiptChange, initialReceiptId, initialImportId }: HandoffDrawerProps) {
  const { t } = useLocale();
  const visible = open ?? isOpen ?? true;
  const client = apiClient;
  const simulation = client?.simulation === true;
  const [selected, setSelected] = useState<number[]>([]);
  const [keep, setKeep] = useState("composition, timing");
  const [change, setChange] = useState("delivery format");
  const [weight, setWeight] = useState(0.8);
  const [returnMode, setReturnMode] = useState<HandoffReturnMode>("json");
  const [preview, setPreview] = useState<HandoffPreview>();
  const [reviewed, setReviewed] = useState(false);
  const [receipt, setReceipt] = useState<HandoffReceipt>();
  const [returned, setReturned] = useState<HandoffImportRecord>();
  const [file, setFile] = useState<File>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();

  useEffect(() => {
    if (!initialReceiptId || !client?.getReceipt) return;
    let active = true;
    setBusy(true);
    client.getReceipt(initialReceiptId).then((value) => {
      if (!active) return;
      setReceipt(value);
      setNotice(t("handoff.restoreReceipt", "Handoff receipt restored from the Studio."));
      onReceiptChange?.(value);
    }).catch((cause: unknown) => { if (active) { setError(safeError(cause, t)); onReceiptChange?.(); } }).finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, [client, initialReceiptId, onReceiptChange, t]);

  useEffect(() => {
    if (!initialImportId || !client?.getImport) return;
    let active = true;
    client.getImport(initialImportId).then((value) => {
      if (!active) return;
      setReturned(value);
      setNotice(t("handoff.restoreAsset", "Returned Library asset restored from the Studio."));
      onReceiptChange?.(undefined, value);
    }).catch((cause: unknown) => { if (active) { setError(safeError(cause, t)); onReceiptChange?.(); } });
    return () => { active = false; };
  }, [client, initialImportId, onReceiptChange, t]);

  if (!visible) return null;

  const chosen = selected.map((index) => sources[index]).filter((source): source is HandoffSource => Boolean(source));

  function resetPreview() {
    setPreview(undefined);
    setReviewed(false);
    setReceipt(undefined);
    setReturned(undefined);
    setNotice(undefined);
  }

  function toggleSource(index: number, checked: boolean) {
    setSelected((items) => checked ? [...new Set([...items, index])] : items.filter((item) => item !== index));
    resetPreview();
  }

  async function run(action: () => Promise<void>) {
    setBusy(true); setError(undefined);
    try { await action(); } catch (cause) { setError(safeError(cause, t)); } finally { setBusy(false); }
  }

  async function createPreview() {
    if (!client || chosen.length === 0) { setError(t(client ? "handoff.selectSource" : "handoff.unavailable", client ? "Select at least one source." : "A verified handoff API is unavailable.")); return; }
    const semantic = { sourceChecksums: chosen.map((source) => source.checksum), keep: terms(keep), change: terms(change), weight, returnMode };
    const command: HandoffCommand = {
      commandId: `cmd_web_${handoffDigest(semantic).slice(0, 24)}`,
      workspaceId: scope.workspaceId,
      projectId: scope.projectId,
      principalId: scope.principalId,
      commandType: "handoff",
      sourceRefs: chosen,
      constraints: { keep: terms(keep), change: terms(change), weights: { preservation: weight } },
      idempotencyKey: `handoff-ui-${handoffDigest(semantic).slice(0, 24)}`,
      returnMode,
      schemaVersion: "1.0",
      inputChecksum: handoffDigest(semantic),
      status: "draft",
    };
    await run(async () => { const value = await client.preview({ scope, command }); setPreview(value); setReviewed(false); setReceipt(undefined); setReturned(undefined); setNotice(t("handoff.noticePreview", "Redacted preview ready. No operation has run.")); });
  }

  async function confirm() {
    if (!client || !preview || !reviewed) return;
    await run(async () => { const value = await client.confirm(preview); setReceipt(value); setNotice(t("handoff.noticeConfirmed", "Handoff confirmed. Manual return upload is now available.")); onReceiptChange?.(value); });
  }

  async function reject() {
    if (!client || !preview) return;
    await run(async () => { const value = await client.reject(preview, "Operator rejected preview"); setReceipt(value); setNotice(t("handoff.noticeRejected", "Handoff preview rejected. Nothing was sent.")); onReceiptChange?.(value); });
  }

  async function upload() {
    if (!client || !receipt || receipt.status !== "confirmed" || !file) return;
    await run(async () => { const value = await client.uploadReturn({ receiptId: receipt.receiptId, file, mimeType: file.type, metadata: { source: "manual_return" }, idempotencyKey: `${receipt.idempotencyKey}:return` }); setReturned(value); setNotice(t("handoff.noticeUploaded", "Manual return imported into the shared Library.")); onReceiptChange?.(receipt, value); });
  }

  async function rollback() {
    if (!client || !receipt) return;
    await run(async () => { const value = await client.rollback(receipt.receiptId); setReceipt(value); setReturned((item) => item ? { ...item, status: "rolled_back" } : undefined); setNotice(t("handoff.noticeRollback", "Rollback recorded. Imported return is no longer active.")); onReceiptChange?.(value); });
  }

  return <aside role="dialog" aria-modal="true" aria-label="External handoff" data-testid="handoff-drawer" data-layout="desktop-drawer-mobile-sheet" style={{ position: "relative", width: "min(100%, 560px)", maxHeight: "100dvh", overflowY: "auto", background: "var(--surface-muted)", color: "var(--text)", padding: 16, display: "grid", gap: 12, fontFamily: "Inter, system-ui, sans-serif" }}>
    <header style={{ display: "flex", justifyContent: "space-between", alignItems: "start", gap: 12 }}><div><div style={{ fontSize: 11, textTransform: "uppercase", letterSpacing: ".12em", color: "var(--muted)" }}>{t("handoff.eyebrow", "External handoff")}</div><h2 style={{ margin: "3px 0" }}>{t("handoff.title", "Redacted transfer")}</h2><p style={{ margin: 0, fontSize: 12, color: "var(--muted)" }}>{t("handoff.copy", "Select semantic sources, review the redacted preview, then confirm explicitly.")}</p></div>{onClose && <button type="button" aria-label="Close handoff" onClick={onClose} style={button}>{t("handoff.close", "Close")}</button>}</header>
    {simulation && <div role="note" style={{ ...card, background: "color-mix(in srgb, var(--warning) 10%, var(--panel))", borderColor: "color-mix(in srgb, var(--warning) 35%, var(--line))", color: "var(--warning)" }}><strong>{t("handoff.simulation", "Simulation")}</strong> — {t("handoff.simulationNote", "fake protocol evidence only. No external system is contacted.")}</div>}
    {!client && <div role="alert" style={{ ...card, background: "color-mix(in srgb, var(--danger) 9%, var(--panel))", borderColor: "color-mix(in srgb, var(--danger) 35%, var(--line))", color: "var(--danger)" }}>{t("handoff.unavailable", "Handoff is unavailable until a verified API client is connected.")}</div>}
    {error && <div role="alert" style={{ ...card, background: "color-mix(in srgb, var(--danger) 9%, var(--panel))", borderColor: "color-mix(in srgb, var(--danger) 35%, var(--line))", color: "var(--danger)" }}>{error}</div>}
    {notice && <div role="status" style={{ ...card, background: "color-mix(in srgb, var(--success) 10%, var(--panel))", borderColor: "var(--success)", color: "var(--success)" }}>{notice}</div>}

    <section aria-labelledby="handoff-source-title" style={card}><h3 id="handoff-source-title" style={{ marginTop: 0 }}>{t("handoff.sourcesHeading", "1. Sources")}</h3><div style={{ display: "grid", gap: 8 }}>{sources.length ? sources.map((source, index) => <label key={`${source.label}-${index}`} style={{ display: "flex", gap: 9, alignItems: "start" }}><input type="checkbox" aria-label={`Include ${source.label}`} checked={selected.includes(index)} onChange={(event) => toggleSource(index, event.target.checked)} /><span><strong>{source.label}</strong><small style={{ display: "block", color: "var(--muted)" }}>{source.kind ?? t("handoff.studioSource", "Studio source")}{source.role ? ` · ${source.role}` : ""}</small></span></label>) : <p style={{ color: "var(--muted)" }}>{t("handoff.noSources", "No eligible source is available.")}</p>}</div></section>

    <section aria-labelledby="handoff-rules-title" style={{ ...card, display: "grid", gap: 10 }}><h3 id="handoff-rules-title" style={{ margin: 0 }}>{t("handoff.semanticHeading", "2. Semantic request")}</h3>
      <label style={field}>{t("handoff.keep", "Keep")}<input aria-label="Keep constraints" value={keep} onChange={(event) => { setKeep(event.target.value); resetPreview(); }} style={inputStyle} /></label>
      <label style={field}>{t("handoff.change", "Change")}<input aria-label="Change constraints" value={change} onChange={(event) => { setChange(event.target.value); resetPreview(); }} style={inputStyle} /></label>
      <label style={field}>{t("handoff.preservationWeight", "Preservation weight")}: {weight.toFixed(1)}<input aria-label="Preservation weight" type="range" min="0" max="1" step="0.1" value={weight} onChange={(event) => { setWeight(Number(event.target.value)); resetPreview(); }} /></label>
      <label style={field}>{t("handoff.returnChannel", "Return channel")}<select aria-label="Return channel" value={returnMode} onChange={(event) => { setReturnMode(event.target.value as HandoffReturnMode); resetPreview(); }} style={inputStyle}><option value="json">{t("handoff.jsonReceipt", "JSON receipt")}</option><option value="redirect">{t("handoff.redirect", "Redirect")}</option><option value="sse">{t("handoff.liveEventStream", "Live event stream")}</option></select></label>
      <button type="button" aria-label="Preview redacted handoff" onClick={() => void createPreview()} disabled={busy || !client || chosen.length === 0} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)", opacity: busy ? .65 : 1 }}>{busy ? t("handoff.working", "Working…") : t("handoff.preview", "Preview redacted handoff")}</button>
    </section>

    {preview && <section aria-labelledby="handoff-preview-title" style={{ ...card, borderColor: "var(--accent)" }}><h3 id="handoff-preview-title" style={{ marginTop: 0 }}>{t("handoff.previewHeading", "3. Redacted preview")}</h3><dl style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "6px 12px", fontSize: 13 }}><dt>{t("handoff.sources", "Sources")}</dt><dd style={{ margin: 0 }}>{(preview.redactedBundle.sourceLabels.length ? preview.redactedBundle.sourceLabels : chosen.map((source) => source.label)).join(", ")}</dd><dt>{t("handoff.keep", "Keep")}</dt><dd style={{ margin: 0 }}>{preview.redactedBundle.keep.join(", ") || t("handoff.none", "None")}</dd><dt>{t("handoff.change", "Change")}</dt><dd style={{ margin: 0 }}>{preview.redactedBundle.change.join(", ") || t("handoff.none", "None")}</dd><dt>{t("handoff.return", "Return")}</dt><dd style={{ margin: 0 }}>{returnModeLabel(preview.redactedBundle.returnMode, t)}</dd></dl><p style={{ fontSize: 12, color: "var(--muted)" }}>{t("handoff.previewNote", "Only pinned semantic fields and checksums are transferred. Paths, secrets, workflow internals, and internal state are excluded.")}</p>
      {!receipt && <><label style={{ display: "flex", gap: 8, fontSize: 13 }}><input aria-label="I reviewed this redacted preview." type="checkbox" checked={reviewed} onChange={(event) => setReviewed(event.target.checked)} /> {t("handoff.reviewed", "I reviewed this redacted preview.")}</label><div style={{ display: "flex", gap: 8, marginTop: 12 }}><button type="button" aria-label="Reject" onClick={() => void reject()} disabled={busy} style={button}>{t("handoff.reject", "Reject")}</button><button type="button" aria-label="Confirm handoff" onClick={() => void confirm()} disabled={busy || !reviewed} style={{ ...button, background: "var(--accent-strong)", color: "var(--panel)" }}>{t("handoff.confirm", "Confirm handoff")}</button></div></>}
    </section>}

      {receipt && <section aria-labelledby="handoff-receipt-title" style={card}><h3 id="handoff-receipt-title" style={{ marginTop: 0 }}>{t("handoff.receipt", "Receipt")}</h3><p><strong>{t(receipt.status === "confirmed" ? "handoff.confirmed" : receipt.status === "rejected" ? "handoff.rejected" : "handoff.rolledBack", receipt.status === "confirmed" ? "Confirmed" : receipt.status === "rejected" ? "Rejected" : "Rolled back")}</strong> · {t("handoff.immutableReceipt", "immutable audit receipt recorded.")}</p>{receipt.status === "confirmed" && <div style={{ display: "grid", gap: 9 }}><label style={field}>{t("handoff.manualReturnFile", "Manual return file")}<input aria-label="Manual return file" type="file" accept="image/*,video/*" onChange={(event) => setFile(event.target.files?.[0])} /></label><button type="button" aria-label="Upload manual return" onClick={() => void upload()} disabled={busy || !file} style={button}>{t("handoff.uploadReturn", "Upload manual return")}</button></div>}{returned && <p role="status"><strong>{returned.label ?? t("handoff.returnedAsset", "Returned asset")}</strong> · {t(returned.status === "rolled_back" ? "handoff.inactive" : "handoff.imported", returned.status === "rolled_back" ? "Inactive" : "Imported")} · {returned.byteSize.toLocaleString()} {t("handoff.bytes", "bytes")}</p>}{receipt.status !== "rolled_back" && <button type="button" aria-label="Rollback receipt" onClick={() => void rollback()} disabled={busy} style={{ ...button, color: "var(--danger)", marginTop: 8 }}>{t("handoff.rollbackReceipt", "Rollback receipt")}</button>}</section>}
  </aside>;
}

export default HandoffDrawer;
