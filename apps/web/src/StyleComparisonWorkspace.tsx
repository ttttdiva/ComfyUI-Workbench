import { useEffect, useMemo, useRef, useState } from "react";
import type { Job } from "./api/types";
import type { CoreGalleryItem, LibraryAsset } from "./api/coreTypes";
import type { PresetRevision } from "./api/presetTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { PromptComponent, VariationProgramApiClient } from "./api/variationProgramTypes";
import type { StyleComparisonClient, StyleComparison, StyleComparisonSummary, StyleSubmitInput } from "./api/styleComparisonTypes";
import { AssetMediaPreview } from "./Gallery";
import type { GalleryMediaItem, ProtectedMediaLoader } from "./Gallery";
import { CompareEvaluationPanel } from "./CompareEvaluation";
import { Button, Card, Checkbox, Dialog, Field, Input, Notice, Select, StatusBadge } from "./StudioPrimitives";
import { StyleRecipeEditor } from "./StyleRecipeEditor";
import { comparisonCellCount, latestSuccessful, operationKey, parseComparisonSeeds, toggleOrdered } from "./styleComparisonState";
import "./StyleComparisonWorkspace.css";

export function styleComparisonIdFromLocation(): string | undefined {
  if (typeof window === "undefined") return undefined;
  const ids = new URLSearchParams(window.location.search).getAll("style_compare");
  return ids.length === 1 && /^vsc_[A-Za-z0-9_-]{8,160}$/.test(ids[0]) ? ids[0] : undefined;
}
function setLocation(id?: string) {
  const url = new URL(window.location.href);
  if (id) url.searchParams.set("style_compare", id); else url.searchParams.delete("style_compare");
  window.history.replaceState(window.history.state, "", url);
}
interface Props {
  api: StyleComparisonClient;
  variationApi: VariationProgramApiClient;
  components: PromptComponent[];
  source?: { previewId: string; combinationId: string };
  sourceStale?: boolean;
  assets?: readonly LibraryAsset[];
  presets?: readonly PresetRevision[];
  models?: readonly ImageModelSelection[];
  loadAssetMedia?: ProtectedMediaLoader;
  onJobCreated: (job: Job) => void;
  onComponentsChanged: (components: PromptComponent[]) => void;
}
const terminal = new Set(["succeeded", "failed", "cancelled", "quarantined"]);
const message = (e: unknown) => e instanceof Error ? e.message : "操作を完了できませんでした。";

export function StyleComparisonWorkspace({ api, variationApi, components, source, sourceStale, assets = [], presets = [], models = [], loadAssetMedia, onJobCreated, onComponentsChanged }: Props) {
  const [query, setQuery] = useState("");
  const [styleIds, setStyleIds] = useState<string[]>([]);
  const [seeds, setSeeds] = useState("");
  const [mode, setMode] = useState<"same_model" | "recipe">("same_model");
  const [preservation, setPreservation] = useState<"prompt" | "reference">("prompt");
  const [comparison, setComparison] = useState<StyleComparison>();
  const [recent, setRecent] = useState<StyleComparisonSummary[]>([]);
  const [selectedCells, setSelectedCells] = useState<string[]>([]);
  const [selectedOutputs, setSelectedOutputs] = useState<string[]>([]);
  const [displayed, setDisplayed] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [consent, setConsent] = useState(false);
  const [editor, setEditor] = useState<PromptComponent | "new">();
  const [compareId, setCompareId] = useState<string>();
  const [compareGallery, setCompareGallery] = useState<CoreGalleryItem[]>([]);
  const [batchGallery, setBatchGallery] = useState<CoreGalleryItem[]>();
  const requestKeys = useRef(new Map<string, string>());
  const live = useRef(0);
  const emitted = useRef(new Set<string>());
  const currentId = useRef<string>();
  const requestSequence = useRef(0);
  currentId.current = comparison?.comparison_id;
  const styles = useMemo(() => components.filter((c) => c.roleId === "style" && c.status === "active" && c.latestRevision), [components]);
  const visible = styles.filter((s) => `${s.latestRevision?.label} ${s.namespacePath}`.toLowerCase().includes(query.toLowerCase()));
  const keyFor = (signature: string) => {
    const found = requestKeys.current.get(signature) ?? operationKey();
    requestKeys.current.set(signature, found); return found;
  };
  const receive = (next: StyleComparison) => {
    currentId.current = next.comparison_id;
    setComparison(next); setLocation(next.comparison_id);
    next.cells.flatMap((c) => c.attempts).forEach((a) => {
      if (a.job && !emitted.current.has(a.job.id)) { emitted.current.add(a.job.id); onJobCreated(a.job); }
    });
  };
  useEffect(() => {
    const generation = ++live.current;
    currentId.current = undefined;
    setComparison(undefined); setRecent([]); setSelectedCells([]); setSelectedOutputs([]);
    setQuery(""); setStyleIds([]); setSeeds(""); setMode("same_model"); setPreservation("prompt");
    setDisplayed({}); setConsent(false); setEditor(undefined); setCompareId(undefined);
    setCompareGallery([]); setBatchGallery(undefined); setBusy(false); setError(undefined);
    requestKeys.current.clear(); emitted.current.clear();
    void api.list().then((rows) => { if (generation === live.current) setRecent(rows); }).catch((e) => { if (generation === live.current) setError(message(e)); });
    const id = styleComparisonIdFromLocation();
    const restoreSequence = ++requestSequence.current;
    if (id) void api.get(id).then((next) => { if (generation === live.current && restoreSequence === requestSequence.current) receive(next); }).catch((e) => { if (generation === live.current) setError(message(e)); });
    return () => { live.current += 1; requestSequence.current += 1; };
    // api identity is the authenticated/scope client boundary.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api]);
  useEffect(() => {
    if (!comparison) return;
    const id = comparison.comparison_id;
    const running = comparison.cells.some((c) => c.attempts.some((a) => a.run_id && (!a.job || !terminal.has(a.job.status))));
    if (!running) return;
    const epoch = live.current;
    const timer = window.setTimeout(() => {
      const seq = ++requestSequence.current;
      void api.get(id).then((next) => { if (epoch === live.current && currentId.current === id && seq === requestSequence.current) receive(next); })
        .catch((e) => { if (epoch === live.current && currentId.current === id) setError(message(e)); });
    }, 2500);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [api, comparison]);
  const create = async () => {
    if (!source || sourceStale || busy) return;
    const epoch = live.current;
    try {
      const imageSeeds = parseComparisonSeeds(seeds);
      comparisonCellCount(styleIds.length, imageSeeds.length);
      const picked = styleIds.map((id) => {
        const style = styles.find((s) => s.latestRevisionId === id);
        if (!style) throw new Error("選択Styleが更新/削除されました。選び直してください。");
        return { component_id: style.componentId, component_revision_id: id };
      });
      const body = { source_preview_id: source.previewId, source_combination_id: source.combinationId, styles: picked, image_seeds: imageSeeds, comparison_mode: mode, preservation };
      setBusy(true); setError(undefined); requestSequence.current += 1;
      const next = await api.create({ ...body, idempotency_key: keyFor(JSON.stringify(body)) });
      if (epoch !== live.current) return;
      receive(next); setSelectedCells(next.cells.map((c) => c.cell_id)); setSelectedOutputs([]); setDisplayed({}); setConsent(false);
      const rows = await api.list(); if (epoch === live.current) setRecent(rows);
    } catch (e) { if (epoch === live.current) setError(message(e)); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  const submit = async (cellIds: string[], action: StyleSubmitInput["action"], expected?: string) => {
    if (!comparison || busy || !cellIds.length) return;
    const epoch = live.current, id = comparison.comparison_id;
    const body = { cell_ids: cellIds, action, expected_attempt_id: expected, accept_metered_generation: consent };
    const signature = JSON.stringify({ id, ...body });
    setBusy(true); setError(undefined); requestSequence.current += 1;
    try {
      const next = await api.submit(id, { ...body, idempotency_key: keyFor(signature) });
      if (epoch === live.current && currentId.current === id) {
        receive(next);
        // A future deliberate reroll uses a new key even when the image seed
        // is unchanged. A failed/unknown result retains its retry key.
        requestKeys.current.delete(signature);
        setConsent(false);
      }
    } catch (e) {
      if (epoch !== live.current || currentId.current !== id) return;
      setError(message(e));
      try { const next = await api.get(id); if (epoch === live.current && currentId.current === id) receive(next); } catch { /* retain last successful images */ }
    } finally { if (epoch === live.current) setBusy(false); }
  };
  const open = async (id: string) => {
    if (!id || busy) return;
    const epoch = live.current; setBusy(true); requestSequence.current += 1;
    try { const next = await api.get(id); if (epoch === live.current) { receive(next); setSelectedCells([]); setSelectedOutputs([]); setDisplayed({}); setConsent(false); setError(undefined); setCompareId(undefined); setCompareGallery([]); setBatchGallery(undefined); } }
    catch (e) { if (epoch === live.current) setError(message(e)); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  const cancel = async (runId: string) => {
    if (!comparison || busy) return;
    const epoch = live.current, id = comparison.comparison_id;
    setBusy(true); requestSequence.current += 1;
    try {
      await api.core.cancelJob(runId);
      if (epoch !== live.current || currentId.current !== id) return;
      const next = await api.get(id);
      if (epoch === live.current && currentId.current === id) receive(next);
    } catch (e) { if (epoch === live.current) setError(message(e)); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  const resolveGallery = async (outputIds: string[]): Promise<CoreGalleryItem[]> => {
    if (!api.core.listGallery) throw new Error("Galleryの取得機能が利用できません。");
    const wanted = [...new Set(outputIds)];
    if (!wanted.length) return [];
    const found = new Map<string, CoreGalleryItem>(), seen = new Set<string>();
    let cursor: string | undefined;
    for (let page = 0; page < 100; page += 1) {
      const result = await api.core.listGallery(cursor);
      result.items.forEach((g) => { if (g.outputVersionId && wanted.includes(g.outputVersionId)) found.set(g.outputVersionId, g); });
      if (found.size === wanted.length || !result.hasMore || !result.nextCursor) break;
      if (seen.has(result.nextCursor)) throw new Error("Gallery cursorが循環しています。");
      seen.add(result.nextCursor); cursor = result.nextCursor;
    }
    if (found.size !== wanted.length) throw new Error("対象OutputVersionをGalleryからすべて取得できませんでした。未取得結果を黙って除外しません。");
    return wanted.map((id) => found.get(id)!);
  };
  const openGallery = async () => {
    if (!comparison || busy) return;
    const epoch = live.current;
    setBusy(true); setError(undefined);
    try {
      const ids = comparison.cells.flatMap((cell) => cell.attempts.flatMap((a) => a.job?.status === "succeeded" && a.job.outputVersionId ? [a.job.outputVersionId] : []));
      const gallery = await resolveGallery(ids);
      if (epoch === live.current) setBatchGallery(gallery);
    } catch (e) { if (epoch === live.current) setError(message(e)); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  const compare = async () => {
    if (busy || selectedOutputs.length < 2 || !api.core.createCompare) return;
    const epoch = live.current;
    setBusy(true); setError(undefined);
    try {
      const gallery = await resolveGallery(selectedOutputs);
      const saved = await api.core.createCompare({ galleryIds: gallery.map((g) => g.id), groupBy: "seed", idempotencyKey: keyFor(`compare:${selectedOutputs.join(":")}`) });
      if (epoch === live.current) { setCompareGallery(gallery); setCompareId(saved.compareId); }
    } catch (e) { if (epoch === live.current) setError(message(e)); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  const move = (id: string, delta: number) => setStyleIds((ids) => {
    const result = [...ids], old = result.indexOf(id), next = old + delta;
    if (old < 0 || next < 0 || next >= result.length) return ids;
    [result[old], result[next]] = [result[next], result[old]]; return result;
  });
  const meterRequired = comparison?.cells.some((c) => c.requires_metered_confirmation);
  return <section className="style-comparison" aria-label="Style Compare">
    <header className="style-toolbar"><h2>Style Compare</h2><Button disabled={busy} onClick={() => { requestSequence.current += 1; currentId.current = undefined; setComparison(undefined); setLocation(); requestKeys.current.clear(); setSelectedCells([]); setSelectedOutputs([]); setDisplayed({}); setCompareGallery([]); setError(undefined); setConsent(false); setCompareId(undefined); setBatchGallery(undefined); }}>New comparison</Button>
      <Select aria-label="Saved Style comparisons" value={comparison?.comparison_id ?? ""} onChange={(e) => void open(e.target.value)} disabled={busy}><option value="">Saved comparisons</option>{recent.map((r) => <option key={r.comparison_id} value={r.comparison_id}>{new Date(r.created_at).toLocaleString()} · {r.cell_count} images</option>)}</Select>
      {comparison && <Button onClick={() => void open(comparison.comparison_id)} disabled={busy}>Refresh</Button>}
    </header>
    {!comparison && <div className="style-setup">
      {!source && <Notice>通常Variationで共通条件のPreviewを作り、1件を選択してください。</Notice>}
      {sourceStale && <Notice tone="warning">共通条件が変更されています。Previewを作り直してください。</Notice>}
      <div className="style-toolbar"><Input aria-label="Search Styles" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search Styles" /><Button onClick={() => setEditor("new")}>New Style</Button></div>
      <div className="style-picks">{visible.map((s) => <div className="style-pick" key={s.componentId}>
        <Checkbox label={s.latestRevision?.label} checked={styleIds.includes(s.latestRevisionId)} onChange={() => setStyleIds((ids) => toggleOrdered(ids, s.latestRevisionId))} />
        <Button variant="quiet" onClick={() => setEditor(s)}>Edit</Button>
        {styleIds.includes(s.latestRevisionId) && <><Button aria-label={`Move ${s.latestRevision?.label} earlier`} onClick={() => move(s.latestRevisionId, -1)}>↑</Button><Button aria-label={`Move ${s.latestRevision?.label} later`} onClick={() => move(s.latestRevisionId, 1)}>↓</Button><span>{styleIds.indexOf(s.latestRevisionId) + 1}</span></>}
      </div>)}</div>
      {!visible.length && <Notice>Styleがありません。New Styleから画風Promptを登録してください。</Notice>}
      <div className="style-toolbar">
        <Field label="Image Seeds" htmlFor="style-seeds" hint="空欄なら全Style共通のSeedをサーバーで決定。複数はカンマ区切り。"><Input id="style-seeds" value={seeds} onChange={(e) => setSeeds(e.target.value)} inputMode="numeric" /></Field>
        <Field label="Comparison" htmlFor="style-mode"><Select id="style-mode" value={mode} onChange={(e) => setMode(e.target.value as typeof mode)}><option value="same_model">Same Model</option><option value="recipe">Model / recipe comparison</option></Select></Field>
        <Field label="Preservation" htmlFor="style-preservation"><Select id="style-preservation" value={preservation} onChange={(e) => setPreservation(e.target.value as typeof preservation)}><option value="prompt">固定Prompt条件</option><option value="reference">共通構図Reference</option></Select></Field>
        <Button variant="primary" onClick={() => void create()} disabled={busy || !source || sourceStale || !styleIds.length}>Preview styles ({styleIds.length})</Button>
      </div>
    </div>}
    {error && <Notice tone="danger" role="alert">{error}</Notice>}
    {comparison && <>
      <div className="style-toolbar"><span>{comparison.cells.length} images · {comparison.image_seeds.length} Seeds</span>
        <Button onClick={() => setSelectedCells(comparison.cells.filter((c) => c.attempts.length === 0).map((c) => c.cell_id))}>Select ungenerated</Button>
        <Button variant="primary" disabled={busy || !selectedCells.length || meterRequired && !consent} onClick={() => void submit(selectedCells, "generate")}>Generate selected ({selectedCells.length})</Button>
        <Button disabled={busy || !comparison.cells.some((c) => c.attempts.at(-1)?.dispatch_pending) || meterRequired && !consent} onClick={() => void submit(comparison.cells.filter((c) => c.attempts.at(-1)?.dispatch_pending).map((c) => c.cell_id), "resume")}>Resume pending</Button>
        <Button disabled={busy || selectedOutputs.length < 2} onClick={() => void compare()}>Compare selected ({selectedOutputs.length})</Button>
        <Button disabled={busy} onClick={() => void openGallery()}>Gallery · this comparison</Button>
      </div>
      {meterRequired && <Checkbox label="この生成操作で従量課金が発生する可能性を確認しました。" checked={consent} onChange={(e) => setConsent(e.target.checked)} />}
      <p className="style-hint">条件は保存済みです。現在のフォームや最新Styleへ差し替えずに生成します。同一Seedは構図の完全一致を保証しません。</p>
      <div className="style-result-grid">{comparison.cells.map((cell) => {
        const latest = cell.attempts.at(-1);
        const successful = latestSuccessful(cell.attempts);
        const shown = cell.attempts.find((a) => a.attempt_id === displayed[cell.cell_id]) ?? successful;
        const output = shown?.job?.output, outputId = shown?.job?.outputVersionId;
        const item: GalleryMediaItem | undefined = output && outputId ? {
          id: outputId, outputVersionId: outputId, assetId: shown?.job?.assetId, title: cell.style_label, label: cell.style_label,
          mediaType: "picture", contentUrl: output.assetRoute, thumbnailUrl: output.thumbnailRoute,
          width: output.width, height: output.height, seed: shown?.image_seed, createdAt: shown?.created_at,
        } : undefined;
        const active = latest && (!latest.job || !terminal.has(latest.job.status));
        const status = latest?.dispatch_pending ? "投入待ち" : latest?.job?.status ?? "未生成";
        return <Card className="style-result" key={cell.cell_id} data-cell-id={cell.cell_id}>
          <div className="style-image">{item ? <AssetMediaPreview item={item} loadAssetMedia={loadAssetMedia ?? api.core.getAssetMedia} /> : <div className="style-placeholder" role="status">{status}</div>}</div>
          <div className="style-card-body"><h3>{cell.style_label}</h3><div className="style-toolbar"><StatusBadge tone={latest?.job?.status === "succeeded" ? "ready" : "quiet"}>{status}</StatusBadge><span>{cell.mechanisms.join(" + ")}</span></div>
            <p>{cell.model_label ?? "Catalog Model"}</p><p>Seed {shown?.image_seed ?? latest?.image_seed ?? cell.image_seed}{(shown?.image_seed ?? latest?.image_seed ?? cell.image_seed) !== cell.image_seed && " · 共通Seedから変更済み"}</p>
            {!latest && <Checkbox label="生成対象" checked={selectedCells.includes(cell.cell_id)} onChange={() => setSelectedCells((ids) => toggleOrdered(ids, cell.cell_id))} />}
            {outputId && <Checkbox label="比較対象" checked={selectedOutputs.includes(outputId)} onChange={() => setSelectedOutputs((ids) => toggleOrdered(ids, outputId))} />}
            <div className="style-card-actions"><Button disabled={busy || !latest || active || meterRequired && !consent} onClick={() => void submit([cell.cell_id], "new_seed", latest?.attempt_id)}>Regenerate · new Seed</Button>
              <details><summary>More</summary><Button disabled={busy || !latest || active || meterRequired && !consent} onClick={() => void submit([cell.cell_id], "same_seed", latest?.attempt_id)}>Regenerate · same Seed</Button>
                {active && latest?.run_id && <Button disabled={busy} onClick={() => void cancel(latest.run_id!)}>Cancel</Button>}
                <Select aria-label={`History ${cell.style_label} Seed ${cell.image_seed}`} value={displayed[cell.cell_id] ?? ""} onChange={(e) => setDisplayed((d) => ({ ...d, [cell.cell_id]: e.target.value }))}><option value="">Latest successful</option>{cell.attempts.filter((a) => a.job?.status === "succeeded").map((a) => <option key={a.attempt_id} value={a.attempt_id}>Take {a.ordinal + 1} · Seed {a.image_seed}</option>)}</Select>
                <p>{cell.positive_prompt}</p><p>{cell.negative_prompt}</p>
              </details></div>
          </div>
        </Card>;
      })}</div>
    </>}
    {editor && <StyleRecipeEditor api={variationApi} component={editor === "new" ? undefined : editor} assets={assets} presets={presets} models={models} onClose={() => setEditor(undefined)} onSaved={(saved) => { onComponentsChanged([...components.filter((c) => c.componentId !== saved.componentId), saved]); }} />}
    {batchGallery && <Dialog title="Gallery · this comparison" onClose={() => setBatchGallery(undefined)} className="style-compare-dialog"><div className="style-result-grid">{batchGallery.map((g) => <Card key={g.id}><AssetMediaPreview item={{ id: g.id, outputVersionId: g.outputVersionId, assetId: g.assetId, title: "Style result", label: "Style result", contentUrl: g.contentUrl, thumbnailUrl: g.thumbnailUrl, mediaType: g.mediaType, mimeType: g.mimeType, width: g.width, height: g.height, createdAt: g.createdAt }} loadAssetMedia={loadAssetMedia ?? api.core.getAssetMedia} /></Card>)}</div>{!batchGallery.length && <Notice>保存済みの生成結果がありません。</Notice>}<a className="studio-button studio-button-secondary" href="?studio=library&section=generated">Open full Gallery</a></Dialog>}
    {compareId && <Dialog title="Compare" onClose={() => setCompareId(undefined)} className="style-compare-dialog"><CompareEvaluationPanel key={compareId} initialCompareId={compareId} galleryItems={compareGallery} apiClient={api.core} loadAssetMedia={loadAssetMedia ?? api.core.getAssetMedia} storageKey={`style-compare:${comparison?.comparison_id}`} /></Dialog>}
  </section>;
}
