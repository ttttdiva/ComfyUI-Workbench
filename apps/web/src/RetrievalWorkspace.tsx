import { useCallback, useEffect, useState, type CSSProperties } from "react";
import { RetrievalApiError } from "./api/retrievalClient";
import { useLocale } from "./i18n";
import type {
  RetrievalAnalyticsReport,
  RetrievalApiClient,
  RetrievalCaseSummary,
  RetrievalFilters,
  RetrievalScope,
  RetrievalSearchPage,
} from "./api/retrievalTypes";
import { InlineHelp } from "./components/ui";

export interface RetrievalWorkspaceProps {
  /** Server-owned retrieval client; explicit simulation hosts inject a fake. */
  apiClient: RetrievalApiClient;
  scope?: RetrievalScope;
}

type TopTab = "search" | "analytics";

const defaultScope: RetrievalScope = { workspaceId: "wsp_demo", projectId: "prj_demo" };
const panel: CSSProperties = { border: "1px solid var(--line)", borderRadius: 10, background: "linear-gradient(155deg, rgba(28,35,46,.96), rgba(22,27,35,.98))", boxShadow: "0 8px 30px rgba(0,0,0,.12)" };
const control: CSSProperties = { width: "100%", minHeight: 34, padding: "0 9px", border: "1px solid var(--line)", borderRadius: 6, color: "var(--text)", background: "var(--surface-muted)", fontSize: 11 };
const quietButton: CSSProperties = { minHeight: 32, padding: "0 11px", border: "1px solid var(--line)", borderRadius: 6, color: "var(--muted)", background: "rgba(255,255,255,.02)", fontSize: 10, fontWeight: 600, cursor: "pointer" };
const primaryButton: CSSProperties = { ...quietButton, borderColor: "var(--accent)", color: "var(--bg)", background: "var(--accent)" };

function errorMessage(error: unknown): string {
  if (error instanceof RetrievalApiError) return error.message;
  return "Retrieval could not be loaded. Reload the projection or try again.";
}

function formatDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date not recorded" : date.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

function statusTone(status: string): string {
  if (status === "succeeded" || status === "completed") return "var(--success)";
  if (status === "failed" || status === "quarantined") return "var(--danger)";
  if (status === "cancelled") return "var(--warning)";
  return "var(--muted)";
}

function initialFilters(): RetrievalFilters {
  return { limit: 2, order: "desc", tagMode: "any", includeQuarantined: false };
}


function humanStatus(status: string): string {
  return ({ succeeded: "完了", completed: "完了", failed: "失敗", quarantined: "隔離", cancelled: "キャンセル", queued: "待機中", running: "実行中" } as Record<string, string>)[status] ?? "確認中";
}
export function RetrievalWorkspace({ apiClient, scope = defaultScope }: RetrievalWorkspaceProps) {
  const { t } = useLocale();
  const client = apiClient;
  const [topTab, setTopTab] = useState<TopTab>("search");
  const [filters, setFilters] = useState<RetrievalFilters>(initialFilters);
  const [page, setPage] = useState<RetrievalSearchPage>();
  const [analytics, setAnalytics] = useState<RetrievalAnalyticsReport>();
  const [error, setError] = useState<unknown>();
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string>();

  const fetchSearch = useCallback(async (reset: boolean) => {
    setBusy(true);
    setError(undefined);
    try {
      const nextFilters = reset ? { ...filters, cursor: null } : { ...filters, cursor: page?.nextCursor ?? null };
      const result = await client.search(scope, nextFilters);
      setPage(reset || !page ? result : { ...result, items: [...page.items, ...result.items] });
      setNotice(reset ? "Search projection reloaded." : undefined);
    } catch (cause) {
      setError(cause);
      if (cause instanceof RetrievalApiError && cause.code === "stale_cursor") setPage((current) => current ? { ...current, nextCursor: null } : current);
    } finally {
      setBusy(false);
    }
  }, [client, filters, page, scope]);

  const fetchAnalytics = useCallback(async () => {
    setBusy(true);
    setError(undefined);
    try {
      setAnalytics(await client.analytics(scope, { ...filters, cursor: null }, ["workflow", "model", "tag", "dimension", "parameter"]));
      setNotice("Analytics rollup refreshed from the shared projection.");
    } catch (cause) {
      setError(cause);
    } finally {
      setBusy(false);
    }
  }, [client, filters, scope]);

  // The callback intentionally captures the current filter/page state; this
  // effect is only the initial and scope-change load, not a filter keystroke.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { void fetchSearch(true); }, [client, scope.workspaceId, scope.projectId]);

  function updateFilter<K extends keyof RetrievalFilters>(key: K, value: RetrievalFilters[K]) {
    setFilters((current) => ({ ...current, [key]: value, cursor: null }));
  }

  function clearFilters() {
    setFilters(initialFilters());
    setNotice("Filters cleared; reload to query the complete projection.");
  }

  const isStale = error instanceof RetrievalApiError && error.code === "stale_cursor";
  const errorText = error ? errorMessage(error) : undefined;

  return (
    <section aria-label="Generation Studio retrieval workspace" data-testid="retrieval-workspace" data-layout="desktop-split-mobile-sheet" className="retrieval-workspace" style={{ display: "grid", gap: 15, color: "var(--text)", fontFamily: "Inter, system-ui, sans-serif" }}>
      <style>{`.retrieval-layout{display:grid;grid-template-columns:minmax(230px,.32fr) minmax(0,1fr);gap:14px;align-items:start}.retrieval-filter-sheet{display:contents}.retrieval-results-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px}.retrieval-provenance{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}@media(max-width:780px){.retrieval-layout{display:block}.retrieval-filter-sheet{display:block;margin-bottom:10px}.retrieval-filter-sheet>summary{cursor:pointer;list-style:none}.retrieval-filter-sheet>summary::-webkit-details-marker{display:none}.retrieval-filter-sheet:not([open]) .retrieval-filter-body{display:none}.retrieval-filter-body{margin-top:8px}.retrieval-results-grid{grid-template-columns:1fr}.retrieval-provenance{grid-template-columns:repeat(2,minmax(0,1fr))}.retrieval-header{align-items:flex-start!important;flex-direction:column}.retrieval-tablist{width:100%;overflow:auto}.retrieval-tablist button{flex:1;white-space:nowrap}}`}</style>
      <header className="retrieval-header" style={{ ...panel, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14, padding: "15px 18px" }}>
        <div>
          <div style={{ color: "var(--muted)", fontSize: 9, letterSpacing: ".13em", textTransform: "uppercase" }}>Generation Studio · Shared Projection</div>
          <h2 style={{ margin: "5px 0 3px", color: "var(--text)", fontFamily: "Georgia, serif", fontSize: 22, fontWeight: 500 }}>{t("retrieval.title", "Retrieval & Learning")} <InlineHelp label={t("retrieval.title", "Retrieval & Learning")}><p>{t("retrieval.copy", "Find evaluated outputs and inspect provenance from the shared project.")}</p><p>Search and analytics are scoped to the current Studio project.</p></InlineHelp></h2>
        </div>
        <div className="retrieval-tablist" role="tablist" aria-label="Retrieval top-level views" style={{ display: "flex", gap: 5 }}>
          <button type="button" role="tab" aria-selected={topTab === "search"} onClick={() => { setTopTab("search"); void fetchSearch(true); }} style={{ ...quietButton, background: topTab === "search" ? "var(--accent)" : "transparent", color: topTab === "search" ? "var(--bg)" : "var(--muted)" }}>Search</button>
          <button type="button" role="tab" aria-selected={topTab === "analytics"} onClick={() => { setTopTab("analytics"); void fetchAnalytics(); }} style={{ ...quietButton, background: topTab === "analytics" ? "var(--accent)" : "transparent", color: topTab === "analytics" ? "var(--bg)" : "var(--muted)" }}>Analytics</button>
        </div>
      </header>

      {errorText && <div role="alert" style={{ ...panel, padding: "10px 13px", borderColor: "color-mix(in srgb, var(--danger) 45%, var(--line))", background: "color-mix(in srgb, var(--danger) 10%, var(--panel))", color: "var(--danger)", fontSize: 11 }}>{errorText} {isStale && <button type="button" onClick={() => void fetchSearch(true)} style={{ ...quietButton, marginLeft: 8, color: "var(--accent-strong)" }}>Reload search</button>}</div>}
      {notice && <div role="status" style={{ ...panel, padding: "9px 13px", borderColor: "color-mix(in srgb, var(--success) 35%, var(--line))", background: "color-mix(in srgb, var(--success) 10%, var(--panel))", color: "var(--success)", fontSize: 11 }}>{notice}</div>}

      <div className="retrieval-layout">
        <details className="retrieval-filter-sheet" open>
          <summary style={{ ...panel, padding: "11px 13px", color: "var(--text)", fontSize: 12, fontWeight: 700 }}>Filters</summary>
          <aside className="retrieval-filter-body" aria-label="Retrieval filters" style={{ ...panel, display: "grid", gap: 10, padding: 14 }}>
            <FilterText label="Search terms" value={filters.text ?? ""} placeholder="reason, tag, workflow…" onChange={(value) => updateFilter("text", value || undefined)} />
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}>
              <FilterText label="Decision" value={typeof filters.decision === "string" ? filters.decision : ""} placeholder="Good / Reject" onChange={(value) => updateFilter("decision", value || undefined)} />
              <FilterText label="Reason contains" value={filters.reason ?? ""} placeholder="why it was rated" onChange={(value) => updateFilter("reason", value || undefined)} />
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}>
              <FilterNumber label="Score min" value={filters.scoreMin} onChange={(value) => updateFilter("scoreMin", value)} />
              <FilterNumber label="Score max" value={filters.scoreMax} onChange={(value) => updateFilter("scoreMax", value)} />
            </div>
            <FilterText label="Tags" value={filters.tags?.join(", ") ?? ""} placeholder="portrait, winner" onChange={(value) => updateFilter("tags", value ? value.split(",").map((tag) => tag.trim()).filter(Boolean) : undefined)} />
            <label style={labelStyle}>Tag matching<select aria-label="Tag matching" value={filters.tagMode ?? "any"} onChange={(event) => updateFilter("tagMode", event.target.value as "any" | "all")} style={control}><option value="any">Any selected tag</option><option value="all">All selected tags</option></select></label>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}>
              <FilterText label="Dimension" value={Object.keys(filters.dimensions ?? {})[0] ?? ""} placeholder="identity" onChange={(value) => updateFilter("dimensions", value ? { [value]: { min: 0 } } : undefined)} />
              <FilterNumber label="Dimension min" value={Object.values(filters.dimensions ?? {})[0] && typeof Object.values(filters.dimensions ?? {})[0] === "object" ? (Object.values(filters.dimensions ?? {})[0] as { min?: number }).min : undefined} onChange={(value) => { const key = Object.keys(filters.dimensions ?? {})[0]; updateFilter("dimensions", key && value !== undefined ? { [key]: { min: value } } : undefined); }} />
            </div>
            <FilterText label="Workflow" value={filters.workflowKey ?? ""} placeholder="workflow key" onChange={(value) => updateFilter("workflowKey", value || undefined)} />
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}><FilterText label="Version" value={filters.workflowVersion ?? ""} placeholder="v1" onChange={(value) => updateFilter("workflowVersion", value || undefined)} /><FilterText label="Model" value={filters.modelChecksums?.join(", ") ?? ""} placeholder="registered model" onChange={(value) => updateFilter("modelChecksums", value ? value.split(",").map((item) => item.trim()).filter(Boolean) : undefined)} /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}><FilterNumber label="Seed" value={filters.seed} onChange={(value) => updateFilter("seed", value)} /><FilterText label="Stage" value={filters.stage ?? ""} placeholder="composition" onChange={(value) => updateFilter("stage", value || undefined)} /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}><FilterText label="Date from" value={filters.dateFrom ?? ""} type="datetime-local" onChange={(value) => updateFilter("dateFrom", value ? new Date(value).toISOString() : undefined)} /><FilterText label="Date to" value={filters.dateTo ?? ""} type="datetime-local" onChange={(value) => updateFilter("dateTo", value ? new Date(value).toISOString() : undefined)} /></div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 7 }}><FilterText label="Pattern" value={filters.patternId ?? ""} placeholder="selected pattern" onChange={(value) => updateFilter("patternId", value || undefined)} /><FilterText label="Identity" value={filters.identityId ?? ""} placeholder="character pack" onChange={(value) => updateFilter("identityId", value || undefined)} /></div>
            <label style={{ ...labelStyle, display: "flex", alignItems: "center", gap: 7, color: "var(--muted)", fontWeight: 500 }}><input type="checkbox" checked={filters.includeQuarantined ?? false} onChange={(event) => updateFilter("includeQuarantined", event.target.checked)} /> Include quarantined in search</label>
            <div style={{ display: "flex", gap: 7, marginTop: 2 }}><button type="button" onClick={clearFilters} style={quietButton}>Clear</button><button type="button" onClick={() => void (topTab === "search" ? fetchSearch(true) : fetchAnalytics())} disabled={busy} style={primaryButton}>{busy ? "Refreshing…" : "Apply filters"}</button></div>
          </aside>
        </details>

        <main aria-label={topTab === "search" ? "Retrieval search results" : "Retrieval analytics"} style={{ minWidth: 0 }}>
          {topTab === "search" ? <SearchResults page={page} busy={busy} onReload={() => void fetchSearch(true)} onLoadMore={() => void fetchSearch(false)} /> : <AnalyticsView report={analytics} busy={busy} onReload={() => void fetchAnalytics()} />}
        </main>
      </div>
    </section>
  );
}

const labelStyle: CSSProperties = { display: "grid", gap: 4, color: "var(--muted)", fontSize: 10, fontWeight: 700 };

function FilterText({ label, value, placeholder, type = "text", onChange }: { label: string; value: string; placeholder?: string; type?: "text" | "datetime-local"; onChange: (value: string) => void }) {
  return <label style={labelStyle}>{label}<input aria-label={label} type={type} value={value} placeholder={placeholder} onChange={(event) => onChange(event.target.value)} style={control} /></label>;
}

function FilterNumber({ label, value, onChange }: { label: string; value?: number; onChange: (value: number | undefined) => void }) {
  return <label style={labelStyle}>{label}<input aria-label={label} type="number" min={label.includes("Score") || label.includes("Dimension") ? 0 : undefined} max={label.includes("Score") || label.includes("Dimension") ? 1 : undefined} step={label.includes("Score") || label.includes("Dimension") ? .05 : 1} value={value ?? ""} onChange={(event) => onChange(event.target.value === "" ? undefined : Number(event.target.value))} style={control} /></label>;
}

function SearchResults({ page, busy, onReload, onLoadMore }: { page?: RetrievalSearchPage; busy: boolean; onReload: () => void; onLoadMore: () => void }) {
  return <section data-testid="retrieval-search-panel" style={{ display: "grid", gap: 10 }}>
    <div style={{ ...panel, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, padding: "11px 14px" }}><div><strong style={{ color: "var(--text)", fontSize: 13 }}>Search results</strong><span style={{ display: "block", marginTop: 3, color: "var(--muted)", fontSize: 10 }}>{page ? `${page.total} matching cases · as of ${formatDate(page.asOf)}` : "Loading the projection…"}</span></div><button type="button" onClick={onReload} disabled={busy} style={quietButton}>{busy ? "Loading…" : "Reload"}</button></div>
    <div className="retrieval-results-grid">{page?.items.map((item) => <ResultCard key={item.caseId} item={item} />) ?? <div style={{ ...panel, padding: 22, color: "var(--muted)", fontSize: 11 }}>Loading evaluated outputs…</div>}</div>
    {page && page.nextCursor && <button type="button" onClick={onLoadMore} disabled={busy} style={{ ...quietButton, justifySelf: "center", minWidth: 150 }}>{busy ? "Loading…" : "Load more"}</button>}
    {page && page.items.length === 0 && <div style={{ ...panel, padding: 24, color: "var(--muted)", textAlign: "center", fontSize: 11 }}>No cases match this filter set. Try clearing one filter.</div>}
  </section>;
}

function ResultCard({ item }: { item: RetrievalCaseSummary }) {
  return <article aria-label={`Retrieval result ${item.provenance.workflowLabel}`} style={{ ...panel, display: "grid", gap: 11, padding: 14 }}>
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "start", gap: 10 }}><div><div style={{ color: "var(--muted)", fontSize: 9, letterSpacing: ".08em", textTransform: "uppercase" }}>{item.provenance.workflowLabel}</div><h3 style={{ margin: "4px 0", color: "var(--text)", fontSize: 14 }}>{item.decision ?? "Not reviewed"} <span style={{ color: "var(--muted)", fontSize: 11, fontWeight: 400 }}>· {item.score === null || item.score === undefined ? "score n/a" : `score ${item.score.toFixed(2)}`}</span></h3></div><span style={{ color: statusTone(item.status), fontSize: 10, fontWeight: 700, textTransform: "capitalize" }}>{humanStatus(item.status)}</span></div>
    <p style={{ minHeight: 31, margin: 0, color: "var(--muted)", fontSize: 11, lineHeight: 1.5 }}>{item.reason ?? "No evaluation reason recorded."}</p>
    <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>{item.tags.map((tag) => <span key={tag} style={{ padding: "3px 6px", border: "1px solid var(--line)", borderRadius: 4, color: "var(--muted)", fontSize: 9 }}>{tag}</span>)}</div>
    <div className="retrieval-provenance" aria-label="Result provenance" style={{ color: "var(--muted)", fontSize: 9, lineHeight: 1.35 }}><Provenance label="Workflow" value={`${item.provenance.workflowLabel} · ${item.provenance.workflowVersionLabel}`} /><Provenance label="Model" value={item.provenance.modelLabel} /><Provenance label="Stage" value={item.provenance.stageLabel} /><Provenance label="Pattern" value={item.provenance.patternLabel} /><Provenance label="Identity" value={item.provenance.identityLabel} /><Provenance label="Created" value={formatDate(item.createdAt)} /></div>
  </article>;
}

function Provenance({ label, value }: { label: string; value: string }) { return <div><span style={{ display: "block", color: "var(--dim)", fontSize: 8, letterSpacing: ".08em", textTransform: "uppercase" }}>{label}</span><span>{value}</span></div>; }

function AnalyticsView({ report, busy, onReload }: { report?: RetrievalAnalyticsReport; busy: boolean; onReload: () => void }) {
  const overall = report?.rollups.find((item) => item.groupBy === "overall");
  return <section data-testid="retrieval-analytics-panel" style={{ display: "grid", gap: 10 }}>
    <div style={{ ...panel, display: "flex", justifyContent: "space-between", gap: 10, alignItems: "center", padding: "11px 14px" }}><div><strong style={{ color: "var(--text)", fontSize: 13 }}>Analytics rollup</strong><span style={{ display: "block", marginTop: 3, color: "var(--muted)", fontSize: 10 }}>{report ? `${report.sampleCount} cases · as of ${formatDate(report.asOf)}` : "Load a report from the shared projection."}</span></div><button type="button" onClick={onReload} disabled={busy} style={quietButton}>{busy ? "Refreshing…" : "Refresh"}</button></div>
    {!report ? <div style={{ ...panel, padding: 25, color: "var(--muted)", fontSize: 11 }}>Select Analytics to inspect success, failure, cancellation, and quarantine separately.</div> : <>
      <div style={{ ...panel, display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(145px,1fr))", gap: 9, padding: 14 }}>{[["Reviewed cases", overall?.acceptedDenominator ?? 0], ["Accepted", overall?.acceptedCount ?? 0], ["Acceptance rate", overall?.acceptanceRate === null || overall?.acceptanceRate === undefined ? "n/a" : `${Math.round(overall.acceptanceRate * 100)}%`], ["Failed", overall?.failureCount ?? 0], ["Cancelled", overall?.cancelledCount ?? 0], ["Quarantined", overall?.quarantinedCount ?? 0]].map(([label, value]) => <div key={String(label)}><div style={{ color: "var(--dim)", fontSize: 9, textTransform: "uppercase", letterSpacing: ".08em" }}>{label}</div><strong style={{ display: "block", marginTop: 4, color: "var(--text)", fontSize: 20, fontWeight: 500 }}>{value}</strong></div>)}</div>
      <div style={{ ...panel, padding: 14 }}><div style={{ color: "var(--text)", fontSize: 12, fontWeight: 700 }}>Definition &amp; sample</div><p style={{ margin: "6px 0 0", color: "var(--muted)", fontSize: 10, lineHeight: 1.5 }}>Definition {report.definitionVersion} · {report.acceptedDenominatorDefinition}</p></div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(245px,1fr))", gap: 10 }}>{report.rollups.filter((item) => item.groupBy !== "overall").map((item) => <article key={`${item.groupBy}:${item.key}`} style={{ ...panel, padding: 13 }}><div style={{ color: "var(--muted)", fontSize: 9, letterSpacing: ".08em", textTransform: "uppercase" }}>{item.groupBy}</div><h3 style={{ margin: "4px 0 11px", color: "var(--text)", fontSize: 13 }}>{item.key}</h3><div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 6, color: "var(--muted)", fontSize: 9 }}><span>Success<br /><strong style={{ color: "var(--success)", fontSize: 15 }}>{item.successCount}</strong></span><span>Failed<br /><strong style={{ color: "var(--danger)", fontSize: 15 }}>{item.failureCount}</strong></span><span>Reviewed<br /><strong style={{ color: "var(--accent-strong)", fontSize: 15 }}>{item.acceptedDenominator}</strong></span></div></article>)}</div>
    </>}
  </section>;
}
