import { useEffect, useRef, useState } from "react";
import type { CatalogImportFormat, CatalogImportPreview, CatalogImportResult, CharacterCatalogApiClient } from "./api/characterCatalogClient";
import { Input, SelectMenu, Textarea } from "./StudioPrimitives";

const MAX_IMPORT_BYTES = 2 * 1024 * 1024;
export function CharacterCatalogImport({ apiClient, onImported }: { apiClient: CharacterCatalogApiClient; onImported: (result: CatalogImportResult) => void }) {
  const [format, setFormat] = useState<CatalogImportFormat>("candidate_json");
  const [content, setContent] = useState("");
  const [preview, setPreview] = useState<CatalogImportPreview>();
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const alive = useRef(true);
  const pending = useRef(false);
  const generation = useRef(0);
  const commitKey = useRef<string>();
  useEffect(() => { alive.current = true; return () => { alive.current = false; generation.current += 1; }; }, []);
  const invalidate = () => { generation.current += 1; setPreview(undefined); setSelected(new Set()); commitKey.current = undefined; setError(undefined); };
  const loadFile = async (file: File | undefined) => {
    if (!file || pending.current) return;
    invalidate(); setContent("");
    const current = generation.current;
    if (file.size > MAX_IMPORT_BYTES) { setError("JSONは2 MiB以下にしてください。"); return; }
    pending.current = true; setBusy(true);
    try {
      const value = await file.text();
      if (alive.current && current === generation.current) setContent(value);
    } catch { if (alive.current && current === generation.current) setError("ファイルを読み込めませんでした。"); }
    finally { pending.current = false; if (alive.current) setBusy(false); }
  };
  const makePreview = async () => {
    if (pending.current || !content.trim()) return;
    invalidate();
    const current = generation.current;
    if (new Blob([content]).size > MAX_IMPORT_BYTES) { setError("JSONは2 MiB以下にしてください。"); return; }
    pending.current = true; setBusy(true);
    try {
      const result = await apiClient.previewImport(format, content);
      if (!alive.current || current !== generation.current) return;
      setPreview(result); setSelected(new Set(result.candidates.filter(item => item.selected_by_default).map(item => item.candidate_id)));
    } catch (reason: unknown) {
      if (alive.current && current === generation.current) setError(reason instanceof Error ? reason.message : "候補を検証できませんでした。");
    } finally { pending.current = false; if (alive.current) setBusy(false); }
  };
  const commit = async () => {
    if (pending.current || !preview || preview.errors.length || !selected.size) return;
    pending.current = true; setBusy(true); setError(undefined);
    const current = generation.current;
    commitKey.current ??= crypto.randomUUID();
    try {
      const result = await apiClient.commitImport(preview.preview_id, preview.checksum, [...selected], commitKey.current);
      if (!alive.current || current !== generation.current) return;
      onImported(result); invalidate(); setContent("");
    } catch (reason: unknown) {
      if (alive.current && current === generation.current) setError(reason instanceof Error ? reason.message : "保存結果を確認できませんでした。同じ選択で再試行できます。");
    } finally { pending.current = false; if (alive.current) setBusy(false); }
  };
  return <section className="character-catalog-import" aria-label="キャラクター候補JSONの取り込み">
    <p className="form-hint">候補を確認してから選択したものだけ保存します。日本語名・作品所属は元データを確認してください。</p>
    <SelectMenu ariaLabel="取り込み形式" value={format} onValueChange={value => { setFormat(value as CatalogImportFormat); invalidate(); }} disabled={busy} options={[{ value: "candidate_json", label: "Danbooru候補JSON" }, { value: "legacy_export", label: "作品・キャラ一覧の書き出しJSON" }]} />
    <Input type="file" accept=".json,application/json" aria-label="候補JSONファイル" disabled={busy} onChange={event => void loadFile(event.target.files?.[0])} />
    <Textarea aria-label="候補JSON本文" placeholder="JSONを貼り付けるか、ファイルを選択" value={content} disabled={busy} onChange={event => { setContent(event.target.value); invalidate(); }} />
    <button type="button" className="secondary-button" disabled={busy || !content.trim()} onClick={() => void makePreview()}>{busy ? "処理中…" : "候補を確認"}</button>
    {error && <p className="form-error" role="alert">{error}</p>}
    {preview && <>
      {preview.errors.map((message, index) => <p className="form-error" role="alert" key={`error-${index}`}>{message}</p>)}
      {preview.warnings.map((message, index) => <p className="form-hint" role="note" key={`warning-${index}`}>{message}</p>)}
      <p className="form-hint">{selected.size} / {preview.candidates.length} 件を選択。投稿数・共起率は所属や生成再現性の保証ではありません。</p>
      <div className="character-catalog-review">{preview.candidates.map(candidate => <label key={candidate.candidate_id}>
        <input type="checkbox" checked={selected.has(candidate.candidate_id)} disabled={busy || preview.errors.length > 0} onChange={event => { const checked = event.target.checked; commitKey.current = undefined; setSelected(current => { const next = new Set(current); if (checked) next.add(candidate.candidate_id); else next.delete(candidate.candidate_id); return next; }); }} />
        <span><strong>{candidate.name}</strong><span>{candidate.canonical_tag}</span><small>{preview.works.find(work => work.work_key === candidate.work_key)?.name} · 投稿数 {candidate.post_count === null ? "未取得" : candidate.post_count.toLocaleString()}{candidate.overlap === null ? "" : ` · 共起率 ${(candidate.overlap * 100).toFixed(1)}%`}{!candidate.selected_by_default ? " · 要確認" : ""}</small></span>
      </label>)}</div>
      <button type="button" className="primary-button" disabled={busy || preview.errors.length > 0 || !selected.size} onClick={() => void commit()}>選択した{selected.size}件を保存</button>
    </>}
  </section>;
}
