import { StyleCatalogImport } from "./StyleCatalogImport";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Button, Checkbox, Dialog, Field, Input, Notice, SelectMenu, Textarea } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import { scopedMediaRoute, type ProtectedMediaLoader } from "./Gallery";
import { useLocale } from "./i18n";
import type { StyleTuningApiClient, StyleTuningCatalog, StyleTuningDraft, StyleTuningManualCandidate, StyleTuningPhase, StyleTuningSession, StyleTuningSessionSummary } from "./api/styleTuningTypes";
import "./StyleTuningPanel.css";

const requestKey = () => `style-${crypto.randomUUID()}`;
const phases: StyleTuningPhase[] = ["regions", "artists", "mix", "manual"];

/** 構造化した候補だけを送る。Prompt の delimiter は入力候補に認めない。 */
export function parseManualStylePool(text: string): StyleTuningManualCandidate[] {
  const pool: StyleTuningManualCandidate[] = [];
  for (const line of text.split(/\r?\n/).map(value => value.trim()).filter(Boolean)) {
    if (line.startsWith("=")) {
      const weight = Number(line.slice(1));
      if (!pool.length || !/^=\s*(?:\d+(?:\.\d*)?|\.\d+)\s*$/.test(line) || !Number.isFinite(weight) || weight < .1 || weight > 1.5 || Math.abs(weight * 10 - Math.round(weight * 10)) > 1e-7) throw new Error("初期重みは候補の次の行に =0.1〜1.5（0.1刻み）で指定してください / Put =0.1–1.5 after a candidate, in steps of 0.1.");
      pool[pool.length - 1].weight = weight;
      pool[pool.length - 1].initial = true;
      continue;
    }
    const inlineWeight = line.match(/\s*=\s*([\d.]+)\s*$/);
    const candidateLine = inlineWeight ? line.slice(0, inlineWeight.index).trim() : line;
    const weight = inlineWeight ? Number(inlineWeight[1]) : 1;
    if (!Number.isFinite(weight) || weight < .1 || weight > 1.5 || Math.abs(weight * 10 - Math.round(weight * 10)) > 1e-7) throw new Error("初期重みは0.1〜1.5（0.1刻み）にしてください / Initial weight must be 0.1–1.5, in steps of 0.1.");
    const kind = ({ "@": "artist", "+": "positive", "-": "negative" } as const)[candidateLine[0] as "@" | "+" | "-"];
    const tag = candidateLine.slice(1).trim().replace(kind === "artist" ? /^artist:/ : /^$/, "").trim();
    if (!kind || !tag || !/^[\p{L}\p{N} _.'()-]+$/u.test(tag) || tag.length > 160) throw new Error("候補は @絵師 / +positive / -negative で指定し、重みやPrompt構文をタグ名に混ぜないでください / Use @artist, +positive or -negative and a safe tag name.");
    const canonicalTag = kind === "artist" ? `artist:${tag}` : tag;
    const normalizedTag = (value: string) => value.toLowerCase().replaceAll("_", " ").replace(/\s+/g, " ").trim();
    if (pool.some(row => row.kind === kind && normalizedTag(row.tag) === normalizedTag(canonicalTag))) throw new Error("候補が重複しています / Duplicate candidate.");
    pool.push({ kind, tag: canonicalTag, weight, initial: Boolean(inlineWeight) });
  }
  if (pool.length > 100) throw new Error("手動候補は100件以内にしてください / Maximum 100 manual candidates.");
  return pool;
}

const manualPoolText = (pool: StyleTuningManualCandidate[] = []) => pool.map(row => `${row.kind === "artist" ? "@" : row.kind === "positive" ? "+" : "-"}${row.tag}${row.initial ? ` =${row.weight}` : ""}`).join("\n");

/** カタログはユーザー入力のみ。絵師名・画像・第三者の埋め込み素材を同梱しない。 */
export function manualStyleCatalog(text: string): StyleTuningCatalog {
  const seen = new Set<string>();
  const candidates = text.split(/\r?\n/).map(line => line.trim()).filter(Boolean).map((line, index) => {
    const [tag, region = "manual"] = line.split("|").map(value => value.trim());
    return { artist_id: `manual_${index + 1}`, tag, region: region || "manual", neighbors: [] as string[] };
  }).filter(row => {
    if (seen.has(row.tag)) return false;
    seen.add(row.tag);
    return Boolean(row.tag);
  });
  if (candidates.length < 2) throw new Error("比較する絵師タグを2件以上入力してください / Enter at least two artist tags.");
  if (candidates.length > 25000) throw new Error("カタログは25,000件以内にしてください / Maximum 25,000 artists.");
  return { schema: "nai-artist-catalog.v1", candidates };
}

export function parseStyleCatalog(text: string): StyleTuningCatalog {
  const value: unknown = JSON.parse(text);
  if (!value || typeof value !== "object" || !("schema" in value) || value.schema !== "nai-artist-catalog.v1" || !("candidates" in value) || !Array.isArray(value.candidates)) throw new Error("nai-artist-catalog.v1 のJSONカタログが必要です / A nai-artist-catalog.v1 JSON catalog is required.");
  if (value.candidates.length < 2 || value.candidates.length > 25000) throw new Error("カタログは2〜25,000件にしてください / Include 2–25,000 artists.");
  const candidates = value.candidates.map(row => {
    if (!row || typeof row !== "object" || typeof row.artist_id !== "string" || typeof row.tag !== "string" || !row.tag.trim() || typeof row.region !== "string" || !Array.isArray(row.neighbors) || !row.neighbors.every((neighbor: unknown) => typeof neighbor === "string")) throw new Error("カタログの artist_id / tag / region / neighbors を確認してください / Invalid catalog entry.");
    return { artist_id: row.artist_id, tag: row.tag, region: row.region, neighbors: row.neighbors as string[] };
  });
  return { schema: "nai-artist-catalog.v1", candidates };
}

function BlindImage({ side, image, loadAssetMedia, ja }: { side: string; image: { status: string; image_url: string | null }; loadAssetMedia?: ProtectedMediaLoader; ja: boolean }) {
  const [source, setSource] = useState<string>();
  const [failed, setFailed] = useState(false);
  const route = scopedMediaRoute(image.image_url ?? undefined);
  useEffect(() => {
    let alive = true;
    let objectUrl: string | undefined;
    setSource(undefined); setFailed(false);
    if (route && loadAssetMedia) void loadAssetMedia(route).then(blob => {
      objectUrl = URL.createObjectURL(blob);
      if (alive) setSource(objectUrl); else URL.revokeObjectURL(objectUrl);
    }).catch(() => { if (alive) setFailed(true); });
    return () => { alive = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [route, loadAssetMedia]);
  return <div className="style-tuning-image" data-testid={`style-image-${side}`}>
    {source ? <img src={source} alt={ja ? `${side === "left" ? "左" : side === "right" ? "右" : side}の比較画像` : `${side === "left" ? "Left" : side === "right" ? "Right" : side} comparison image`} /> : <p role="status">{failed ? (ja ? "画像を読み込めません。状態を再読込してください。" : "Image unavailable. Refresh status.") : image.status === "failed" ? (ja ? "生成に失敗しました" : "Generation failed") : route && !loadAssetMedia ? (ja ? "画像へのアクセスが利用できません" : "Image access unavailable") : route ? (ja ? "画像を読込中…" : "Loading image…") : (ja ? "画像を待っています" : "Waiting for image")}</p>}
  </div>;
}

function StarRating({ side, value, disabled, onChange, ja, allowUnrated = false }: { side: string; value: number; disabled: boolean; onChange: (value: number) => void; ja: boolean; allowUnrated?: boolean }) {
  const id = useId();
  const label = ja ? `${side === "left" ? "左" : side === "right" ? "右" : side}の好み` : `${side === "left" ? "Left" : side === "right" ? "Right" : side} preference`;
  return <fieldset className="style-tuning-stars" disabled={disabled}><legend>{label}</legend><div>{[1, 2, 3, 4, 5].map(stars => <label key={stars} data-selected={stars <= value}><input type="radio" name={id} value={stars} checked={value === stars} onChange={() => onChange(stars)} aria-label={`${label} ${stars} ${ja ? "つ星" : "stars"}`} /><span aria-hidden="true">★</span></label>)}</div><small>{value ? `${value} / 5` : ja ? "未評価" : "Unrated"}</small>{allowUnrated && <Button disabled={disabled} aria-pressed={!value} onClick={() => onChange(0)}>{ja ? "評価なし" : "No rating"}</Button>}</fieldset>;
}

function StyleHistoryEntry({ row, ja }: { row: Record<string, unknown>; ja: boolean }) {
  const record = (value: unknown): Record<string, unknown> | undefined => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
  const ratings = record(row.ratings);
  const slots = Array.isArray(row.slots) ? row.slots.map(record).filter((value): value is Record<string, unknown> => Boolean(value)) : [];
  const pairReveal = record(row.reveal);
  return <li><details className="style-tuning-details"><summary>{String(row.phase ?? "")} · {String(row.status ?? "")}{typeof row.base_prompt_index === "number" ? ` · Base ${row.base_prompt_index + 1}` : ""}</summary>
    {typeof row.base_prompt === "string" && <p>{row.base_prompt}</p>}
    {slots.map((slot, index) => { const reveal = record(slot.reveal); return <div key={String(slot.slot_id ?? index)}><strong>{ja ? "画像" : "Image"} {index + 1} · {typeof slot.rating === "number" ? `★${slot.rating}` : ja ? "評価なし" : "No rating"}</strong>{reveal && <><p>Positive: {String(reveal.positive_tags ?? "—")}</p><p>Negative: {String(reveal.negative_tags ?? "—")}</p></>}</div>; })}
    {!slots.length && ratings && <p>{ja ? "左" : "Left"}: {String(ratings.left ?? "—")} / {ja ? "右" : "Right"}: {String(ratings.right ?? "—")}</p>}
    {pairReveal && <><p>Positive: {String(pairReveal.left_tags ?? "—")} / {String(pairReveal.right_tags ?? "—")}</p></>}
  </details></li>;
}

export interface StyleTuningPanelProps {
  apiClient: StyleTuningApiClient;
  draft?: StyleTuningDraft;
  loadAssetMedia?: ProtectedMediaLoader;
  initialSessionId?: string;
  onSessionChange?: (id: string) => void;
  onNewSession?: () => void;
  onUseTags: (tags: string, negativeTags?: string) => void;
  onClose: () => void;
}

export function StyleTuningPanel({ apiClient, draft, loadAssetMedia, initialSessionId, onSessionChange, onNewSession, onUseTags, onClose }: StyleTuningPanelProps) {
  const { locale } = useLocale();
  const ja = locale === "ja";
  const copy = (jp: string, en: string) => ja ? jp : en;
  const [sessions, setSessions] = useState<StyleTuningSessionSummary[]>([]);
  const [session, setSession] = useState<StyleTuningSession>();
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [stale, setStale] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [title, setTitle] = useState("");
  const [tags, setTags] = useState("");
  const [catalog, setCatalog] = useState<StyleTuningCatalog>();
  const [fileName, setFileName] = useState("");
  const [atlasImportId, setAtlasImportId] = useState<string>();
  const [catalogBusy, setCatalogBusy] = useState(false);
  const [profileName, setProfileName] = useState("");
  const [promptSetName, setPromptSetName] = useState("");
  const [presetName, setPresetName] = useState("");
  const [basePrompts, setBasePrompts] = useState("");
  const [manualPool, setManualPool] = useState("");
  const [phase3Pool, setPhase3Pool] = useState<string[]>([]);
  const [forkSource, setForkSource] = useState<StyleTuningSession>();
  const [batchSize, setBatchSize] = useState(2);
  const [ratings, setRatings] = useState<Record<string, number | null>>({});
  const [activeSlot, setActiveSlot] = useState(0);
  const [history, setHistory] = useState<Array<Record<string, unknown>>>();
  const [historyOpen, setHistoryOpen] = useState(false);
  const [savedPresetName, setSavedPresetName] = useState("");
  const [left, setLeft] = useState(0);
  const [right, setRight] = useState(0);
  const [acceptMetered, setAcceptMetered] = useState(false);
  const [mediaRefresh, setMediaRefresh] = useState(0);
  const lock = useRef(false);
  const epoch = useRef(0);
  const alive = useRef(true);
  const firstSessionId = useRef(initialSessionId).current;
  const onSessionChangeRef = useRef(onSessionChange);
  onSessionChangeRef.current = onSessionChange;
  useEffect(() => { alive.current = true; return () => { alive.current = false; epoch.current += 1; }; }, []);

  const adopt = useCallback((next: StyleTuningSession) => {
    setSession(next);
    setSessions(current => [next, ...current.filter(row => row.session_id !== next.session_id)]);
    onSessionChangeRef.current?.(next.session_id);
    setStale(false);
  }, []);

  useEffect(() => {
    let current = true;
    setLoading(true);
    void apiClient.listSessions().then(async rows => {
      if (!current) return;
      setSessions(rows);
      const id = firstSessionId ?? rows[0]?.session_id;
      if (id) {
        const restored = await apiClient.getSession(id);
        if (current) adopt(restored);
      }
    }).catch(reason => { if (current) { setStale(true); setError(reason instanceof Error ? reason.message : "Style tuning could not be loaded."); } }).finally(() => { if (current) setLoading(false); });
    return () => { current = false; };
  }, [adopt, apiClient, firstSessionId]);

  const batch = session?.current_batch;
  const pair = batch ? undefined : session?.current_pair;
  const current = batch ?? pair;
  const bayesian = session?.algorithm === "hierarchical-gaussian-thompson.v1";
  const sessionPhases = bayesian ? phases : phases.slice(0, 3);
  useEffect(() => { setLeft(pair?.ratings?.left ?? 0); setRight(pair?.ratings?.right ?? 0); setAcceptMetered(false); }, [pair?.pair_id, pair?.status, pair?.ratings?.left, pair?.ratings?.right, session?.session_id]);
  useEffect(() => {
    setRatings(Object.fromEntries((batch?.slots ?? []).map(slot => [slot.slot_id, batch?.ratings?.[slot.slot_id] ?? slot.rating ?? null])));
    setActiveSlot(0); setAcceptMetered(false);
  }, [batch?.batch_id, batch?.status, batch?.ratings, batch?.slots, session?.session_id]);
  useEffect(() => { setHistory(undefined); }, [session?.session_id, session?.revision]);
  useEffect(() => {
    if (!session || !historyOpen || !apiClient.getHistory) return;
    let isCurrent = true;
    void apiClient.getHistory(session.session_id).then(value => { if (isCurrent) setHistory(value); }).catch(reason => { if (isCurrent) setError(reason instanceof Error ? reason.message : String(reason)); });
    return () => { isCurrent = false; };
  }, [apiClient, historyOpen, session]);

  // 読取だけの状態確認。生成、先行生成、再試行は起こさない。
  useEffect(() => {
    if (!session || current?.status !== "generating" || stale || busy) return;
    const snapshotEpoch = epoch.current;
    let isCurrent = true;
    const timer = window.setTimeout(() => {
      void apiClient.getSession(session.session_id).then(next => {
        if (isCurrent && snapshotEpoch === epoch.current) adopt(next);
      }).catch(reason => { if (isCurrent && snapshotEpoch === epoch.current) { setStale(true); setError(reason instanceof Error ? reason.message : "Status could not be loaded."); } });
    }, 1500);
    return () => { isCurrent = false; window.clearTimeout(timer); };
  }, [adopt, apiClient, busy, current?.status, session, stale]);

  const run = async (action: () => Promise<StyleTuningSession>, mutating = true) => {
    if (lock.current) return;
    lock.current = true; setBusy(true); setError(undefined); setNotice(undefined);
    const operationEpoch = ++epoch.current;
    try { const next = await action(); if (alive.current && epoch.current === operationEpoch) adopt(next); }
    catch (reason) { if (alive.current && epoch.current === operationEpoch) { setError(reason instanceof Error ? reason.message : "Style tuning request failed."); if (mutating) setStale(true); } }
    finally { lock.current = false; if (alive.current && epoch.current === operationEpoch) setBusy(false); }
  };
  const mutation = () => ({ expected_revision: session!.revision, idempotency_key: requestKey() });
  const newSession = () => { if (lock.current) return; onNewSession?.(); ++epoch.current; setSession(undefined); setForkSource(undefined); setLeft(0); setRight(0); setAcceptMetered(false); setError(undefined); setNotice(undefined); setStale(false); };
  const editConditions = () => {
    if (!session || lock.current) return;
    onNewSession?.(); setForkSource(session); setTitle(`${session.title} · fork`); setProfileName(session.profile?.name ?? ""); setPromptSetName(session.profile?.prompt_set_id ?? ""); setPresetName(session.preset_name ?? "");
    setBasePrompts((session.base_prompts ?? [session.fixed_settings.prompt]).join("\n\n")); setManualPool(manualPoolText(session.manual_pool)); setPhase3Pool(session.phase3_pool ?? []);
    setSession(undefined); setAcceptMetered(false); setNotice(undefined); setError(undefined);
  };
  const create = () => {
    if ((!draft && !forkSource) || lock.current || catalogBusy) return;
    try {
      const promptRows = basePrompts.split(/\n\s*\n/).map(value => value.trim()).filter(Boolean);
      if (promptRows.length > 10) throw new Error(copy("base promptは10件以内にしてください", "Maximum 10 base prompts."));
      if (promptSetName.trim() && !/^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$/.test(promptSetName.trim())) throw new Error(copy("prompt set IDは英数字で始まる英数字・.・_・:・- で指定してください。表示名はprofile名に入力できます。", "Prompt set ID must start with a letter or number and use letters, numbers, . _ : or -. Put a display name in Profile name."));
      const parsedPool = parseManualStylePool(manualPool);
      if (parsedPool.some(row => row.kind === "negative" && row.weight !== 1)) throw new Error(copy("Negative重みの実API効果は未検証のため、現在は =1 の候補だけ利用できます。", "Weighted negative behavior is unverified; negative candidates currently require =1."));
      const options = { title: title.trim() || "Style tuning", algorithm: "hierarchical-gaussian-thompson.v1" as const, profile: { name: profileName.trim() || title.trim() || "Style profile", ...(promptSetName.trim() ? { prompt_set_id: promptSetName.trim() } : {}) }, ...(presetName.trim() ? { preset_name: presetName.trim() } : {}), base_prompts: promptRows.length ? promptRows : [draft?.imageRequest.prompt ?? forkSource!.fixed_settings.prompt], manual_pool: parsedPool, phase3_pool: phase3Pool, idempotency_key: requestKey() };
      if (forkSource && apiClient.forkSession) void run(() => apiClient.forkSession!(forkSource.session_id, { ...options, ...(draft ? { imageRequest: draft.imageRequest } : {}) }));
      else {
        const inputCatalog = catalog ?? manualStyleCatalog(tags);
        void run(() => apiClient.createSession({ ...options, catalog: inputCatalog, ...(atlasImportId ? { atlas_import_id: atlasImportId } : {}), imageRequest: draft!.imageRequest }));
      }
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Invalid catalog."); }
  };
  const generate = () => {
    if (!session || stale || lock.current || (session.requires_metered_confirmation !== false && !acceptMetered) || (current && !["rated", "skipped"].includes(current.status) && !current.can_resume)) return;
    const accepted = acceptMetered;
    setAcceptMetered(false);
    void run(() => apiClient.nextPair(session.session_id, { ...mutation(), action: current?.can_resume ? "resume" : "next", accept_metered_generation: accepted, ...(bayesian ? { batch_size: Math.max(session.phase === "mix" || session.phase === "manual" ? 2 : 1, batchSize) } : {}) }));
  };
  const importCatalog = async (file?: File) => {
    if (!file) return;
    if (file.size > 8_000_000) { setError(copy("JSONは8MB以内にしてください", "JSON must be at most 8 MB.")); return; }
    try { const parsed = parseStyleCatalog(await file.text()); if (alive.current) { setCatalog(parsed); setAtlasImportId(undefined); setFileName(file.name); setError(undefined); } }
    catch (reason) { if (alive.current) setError(reason instanceof Error ? reason.message : "Invalid JSON catalog."); }
  };
  const phaseLabel = (phase: StyleTuningPhase) => ({ regions: copy("領域", "Regions"), artists: copy("絵師", "Artists"), mix: copy("混合", "Mix"), manual: copy("手動候補", "Manual pool") })[phase];
  const pending = Boolean(current && ["planned", "generating", "ready", "failed"].includes(current.status));
  const canGenerate = Boolean(session && !stale && !busy && (!current || ["rated", "skipped"].includes(current.status) || current.can_resume));
  const ready = pair?.status === "ready" && Boolean(pair.left.image_url && pair.right.image_url);
  const terminalStates = ["succeeded", "failed", "cancelled", "quarantined"];
  const batchReady = Boolean(batch && ["ready", "failed"].includes(batch.status) && batch.slots.every(slot => terminalStates.includes(slot.status)) && batch.slots.some(slot => Boolean(slot.image_url)));
  const batchCanSkip = Boolean(batch && pending && batch.slots.every(slot => [...terminalStates, "planned"].includes(slot.status)));
  const exportTags = session?.phase === "manual" && bayesian ? session.exports?.positive_tags ?? "" : session?.exports?.positive_tags ?? session?.champion?.tags ?? session?.rankings.find(row => row.evaluated !== false && row.tag)?.tag ?? "";
  const negativeTags = session?.exports?.negative_tags ?? "";
  const blockedReason = draft?.blockedReason || (!draft?.selection || draft.selection.providerFamily !== "novelai" || draft.selection.transport === "browser" ? copy("CreateでNovelAI APIモデルを選択してください", "Choose a NovelAI API model in Create.") : !draft.selection.available ? copy("選択したモデルは現在利用できません", "The selected model is unavailable.") : "");

  const saveBatchRatings = () => { if (session && batch && batchReady && !busy && !stale) void run(() => apiClient.ratePair(session.session_id, { ...mutation(), batch_id: batch.batch_id, ratings: Object.fromEntries(batch.slots.map(slot => [slot.slot_id, slot.image_url ? ratings[slot.slot_id] ?? null : null])) })); };
  const skipBatch = () => { if (session && batch && batchCanSkip && !busy && !stale) void run(() => apiClient.skipPair(session.session_id, { ...mutation(), batch_id: batch.batch_id })); };
  const keyboardHandler = useRef<(event: KeyboardEvent) => void>(() => undefined);
  keyboardHandler.current = event => {
    if (typeof document !== "undefined" && document.querySelector(".style-tuning-dialog .inline-help-popover, .style-tuning-dialog .inline-help-trigger[aria-expanded=\"true\"]")) return;
    if (!batch || !session || busy || stale || event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target;
    if (target instanceof HTMLElement && (target.isContentEditable || target.closest("textarea, input:not([type=radio]), [role=combobox], [role=listbox], [role=menu], .studio-select-menu-content"))) return;
    const slot = batch.slots[activeSlot];
    const key = event.key.toLowerCase();
    if (event.key === "Escape" && batchReady) { event.preventDefault(); event.stopImmediatePropagation(); setRatings(Object.fromEntries(batch.slots.map(row => [row.slot_id, null]))); return; }
    if (/^[0-5]$/.test(key) && batchReady && slot?.image_url) { event.preventDefault(); setRatings(value => ({ ...value, [slot.slot_id]: Number(key) || null })); }
    else if (event.key === "Backspace" && batchReady && slot) { event.preventDefault(); setRatings(value => ({ ...value, [slot.slot_id]: null })); }
    else if (event.key === "ArrowRight" || event.key === "ArrowLeft") { event.preventDefault(); setActiveSlot(value => (value + (event.key === "ArrowRight" ? 1 : batch.slots.length - 1)) % batch.slots.length); }
    else if (key === "s" && batchCanSkip) { event.preventDefault(); skipBatch(); }
    else if (key === "z" && session.can_undo && batch.status !== "generating") { event.preventDefault(); void run(() => apiClient.undo(session.session_id, mutation())); }
    else if (event.key === "Enter" && batchReady && target instanceof HTMLElement && target.closest(".style-tuning-side")) { event.preventDefault(); saveBatchRatings(); }
  };
  useEffect(() => {
    const handle = (event: KeyboardEvent) => keyboardHandler.current(event);
    window.addEventListener("keydown", handle, true);
    return () => window.removeEventListener("keydown", handle, true);
  }, []);

  const styleTuningHelp = <InlineHelp label="Style tuning">
    <p>{copy("1〜10枚をブラインドで評価します。領域はGaussian、絵師は特徴量・個別偏差・batch共通誤差を使うベイズ探索です。混合・手動候補は2枚以上で比較します。", "Rate 1–10 blind images. Gaussian region estimates and Bayesian artist exploration use features, artist effects and shared batch error. Mix and manual comparisons need at least two images.")}</p>
    <ul>
      <li>{copy("Base prompt、Createの設定、catalog、手動候補poolから条件を作ります。", "Set conditions with base prompts, the current Create settings, a catalog, and an optional manual candidate pool.")}</li>
      <li>{copy("Base promptは最大10件。空欄ならCreateの構図Promptを使い、batch内では同じbaseを使って次のラウンドで順に切り替えます。", "Use up to 10 base prompts. Leave them empty to use Create; each batch shares one base and rotates at the next round.")}</li>
      <li>{copy("絵師タグは任意で「タグ | 領域名」として入力でき、手入力だけでも開始できます。", "Artist tags may be entered as “tag | region”; manual tags alone are enough to start.")}</li>
      <li>{copy("手動poolは1行に @絵師 / +positive / -negative。=0.7を行末または次の行に置き、重みは0.1〜1.5の0.1刻みです。明示しない絵師は先頭3人を1.0 / 0.7 / 0.5で開始します。", "The manual pool accepts one @artist / +positive / -negative per line. Put =0.7 inline or on the next line; weights use 0.1–1.5 in steps of 0.1. Without explicit weights, the first three artists start at 1.0 / 0.7 / 0.5.")}</li>
      <li>{copy("カタログはnai-artist-catalog.v1のcandidates配列で、artist_id / tag / region / neighborsを含みます。", "A catalog uses the nai-artist-catalog.v1 candidates array with artist_id, tag, region, and neighbors.")}</li>
      <li>{copy("現在のCreateのモデル・構図・Negative・品質設定を固定し、左右のseedを揃えて比較します。", "The current Create model, composition, Negative, and quality settings are fixed so both sides use the same seed.")}</li>
      <li>{copy("この画面では生成せず、明示的な生成操作で次のbatchまたはペアだけを作成します。", "This screen does not generate until you explicitly request the next batch or pair.")}</li>
      <li>{copy("評価画面では矢印キーで画像を選び、1〜5で評価、0またはBackspaceで評価なし、Escで全評価を消去、Enterで保存、Sでskip、Zでundoができます。閉じるには右上の閉じるボタンを使います。", "In the rating view, use Arrow keys to select, 1–5 to rate, 0 or Backspace for unrated, Esc to clear ratings, Enter to save, S to skip, and Z to undo. Use the close button in the upper right to leave.")}</li>
      <li>{copy("profileのchampionタグだけをpresetへ保存できます。同名presetは置換され、保存操作では生成しません。", "A preset saves only the profile’s champion tags. The same name replaces the saved preset, and saving never generates images.")}</li>
    </ul>
  </InlineHelp>;
  return <Dialog title={<>{copy("Style tuning · 絵柄の好みを探す", "Style tuning · Find your style")} {styleTuningHelp}</>} onClose={onClose} onKeyDown={event => { if (event.key === "Escape" && !batchReady) { event.stopPropagation(); onClose(); } }} className="style-tuning-dialog">
    <div className="style-tuning-panel" aria-busy={busy || loading}>
      <div className="style-tuning-session-bar">
        <SelectMenu ariaLabel={copy("保存したセッション", "Saved sessions")} value={session?.session_id ?? ""} placeholder={copy("新しいセッション", "New session")} disabled={busy || loading || !sessions.length} options={sessions.map(row => ({ value: row.session_id, label: `${row.title} · ${row.rated_count} ${copy("評価", "rated")}` }))} onValueChange={id => { setAcceptMetered(false); void run(() => apiClient.getSession(id), false); }} />
        <Button disabled={busy || loading} onClick={newSession}>{copy("新規", "New")}</Button>
        <Button disabled={busy || loading} onClick={() => { setMediaRefresh(value => value + 1); if (session) void run(() => apiClient.getSession(session.session_id), false); else { setLoading(true); void apiClient.listSessions().then(rows => { setSessions(rows); setStale(false); setError(undefined); }).catch(reason => setError(String(reason))).finally(() => setLoading(false)); } }}>{copy("状態を再読込", "Refresh status")}</Button>
      </div>
      {error && <Notice tone="warning" role="alert">{error}{stale && <span> {copy("受付状況を再読込してから操作してください。自動再送はしません。", "Refresh status before continuing. Nothing is resubmitted automatically.")}</span>}</Notice>}
      {notice && <Notice tone="ready" role="status">{notice}</Notice>}
      {loading ? <p role="status">{copy("保存したセッションを読込中…", "Loading saved sessions…")}</p> : !session ? <section className="style-tuning-setup">
        {forkSource && <Notice tone="info">{copy("条件を編集して新しいprofileへ分岐します。元の評価とchampionは元セッションに残り、新しい条件の実測には合算しません。", "Fork into a new profile with edited conditions. Original ratings and champions stay in the source session; they are not observations for the new conditions.")}</Notice>}
        {blockedReason && !forkSource && <Notice tone="warning">{blockedReason}</Notice>}
        <Field label={copy("セッション名", "Session title")} htmlFor="style-session-title"><Input id="style-session-title" value={title} maxLength={120} onChange={event => setTitle(event.target.value)} /></Field>
        <div className="style-tuning-profile-fields"><Field label={copy("profile名", "Profile name")} htmlFor="style-profile"><Input id="style-profile" value={profileName} maxLength={120} onChange={event => setProfileName(event.target.value)} /></Field><Field label={copy("prompt set ID", "Prompt set ID")} htmlFor="style-prompt-set"><Input id="style-prompt-set" value={promptSetName} maxLength={160} onChange={event => setPromptSetName(event.target.value)} /></Field><Field label={copy("preset名", "Preset name")} htmlFor="style-preset"><Input id="style-preset" value={presetName} maxLength={120} onChange={event => setPresetName(event.target.value)} /></Field></div>
        <Field label={copy("base prompt · 空行で区切る", "Base prompts · separate with a blank line")} htmlFor="style-base-prompts"><Textarea id="style-base-prompts" value={basePrompts} rows={4} onChange={event => setBasePrompts(event.target.value)} /></Field>
        {!forkSource && <>
        <StyleCatalogImport apiClient={apiClient} disabled={busy} ja={ja} onBusyChange={setCatalogBusy} onCatalog={(value, source, importId) => { setCatalog(value); setAtlasImportId(importId); setFileName(source); setError(undefined); }} />
        <Field label={copy("絵師タグ · 1行に1件", "Artist tags · one per line")} htmlFor="style-manual-tags"><Textarea id="style-manual-tags" value={tags} rows={5} disabled={Boolean(catalog)} onChange={event => { setTags(event.target.value); setAtlasImportId(undefined); }} /></Field>
        <div className="style-tuning-import"><label className="studio-button studio-button-secondary">{copy("JSONカタログを取り込む", "Import JSON catalog")}<input type="file" accept=".json,application/json" aria-label={copy("JSONカタログを取り込む", "Import JSON catalog")} onChange={event => { void importCatalog(event.target.files?.[0]); event.target.value = ""; }} /></label>{catalog && <><span>{fileName} · {catalog.candidates.length} {copy("件", "artists")}</span><Button onClick={() => { setCatalog(undefined); setAtlasImportId(undefined); setFileName(""); }}>{copy("取込を解除", "Remove import")}</Button></>}</div>
        </>}
        <Field label={copy("第4段階の手動候補pool", "Phase 4 manual candidate pool")} htmlFor="style-manual-pool"><Textarea id="style-manual-pool" value={manualPool} rows={5} onChange={event => setManualPool(event.target.value)} /></Field>
        <small>{copy("negative重みの実API効果は未検証です。現在はnegative候補の重み =1 だけ利用できます。", "Weighted negative behavior on the real API is unverified. Negative candidates currently require weight =1.")}</small>
        {forkSource && Boolean(forkSource.rankings.length) && <details className="style-tuning-details"><summary>{copy("混合の候補pool · 最大6人", "Mix candidate pool · up to 6 artists")}</summary>{forkSource.rankings.filter(row => row.artist_id && row.evaluated !== false).slice(0, 20).map(row => <Checkbox key={row.artist_id} label={row.tag ?? row.artist_id!} checked={phase3Pool.includes(row.artist_id!)} disabled={!phase3Pool.includes(row.artist_id!) && phase3Pool.length >= 6} onChange={event => setPhase3Pool(value => event.target.checked ? [...value, row.artist_id!] : value.filter(id => id !== row.artist_id))} />)}</details>}
        <div className="style-tuning-fixed"><strong>{draft?.selection?.label ?? copy("モデル未選択", "No model selected")}</strong><p>{draft?.imageRequest.prompt || copy("Createの構図Promptを入力してください", "Enter your composition prompt in Create.")}</p></div>
        <p className="style-tuning-algorithm">{copy("算法", "Algorithm")}: hierarchical-gaussian-thompson.v1</p>
        <Button variant="primary" disabled={busy || catalogBusy || stale || (!forkSource && (Boolean(blockedReason) || !draft?.imageRequest.prompt.trim() || (!catalog && !tags.trim())))} loading={busy} onClick={create}>{forkSource ? copy("編集条件でforkを作る", "Create fork with edited conditions") : copy("セッションを作る", "Create session")}</Button>{forkSource && <Button disabled={busy} onClick={() => { adopt(forkSource); setForkSource(undefined); }}>{copy("元のprofileへ戻る", "Return to source profile")}</Button>}
      </section> : <>
        <div className="style-tuning-progress"><ol aria-label={copy("探索フェーズ", "Exploration phases")}>{sessionPhases.map((phase, index) => <li key={phase} aria-current={session.phase === phase ? "step" : undefined}><span>{index + 1}</span>{phaseLabel(phase)}</li>)}</ol><span>{session.rated_count} {bayesian ? copy("batch評価済み", "batches rated") : copy("ペア評価済み", "pairs rated")}</span></div>
        <div className="style-tuning-profile-summary"><strong>{session.profile?.name ?? session.title}</strong>{session.profile?.prompt_set_id && <span>Prompt set: {session.profile.prompt_set_id}</span>}{session.preset_name && <span>Preset: {session.preset_name}</span>}<small>{copy("算法", "Algorithm")}: {session.algorithm ?? "empirical-balanced-exploration.v1"}</small>{apiClient.forkSession && <Button disabled={busy || stale} onClick={editConditions}>{copy("条件を編集 / fork", "Edit conditions / fork")}</Button>}</div>
        {bayesian && <small>{copy("段階移行の目安は領域60枚 / 高評価5人です。最低条件は混合候補2人・手動pool1件。目安への到達だけで自動移行・生成はしません。", "Phase guidance: 60 region images / 5 high-rated artists. Minimums: 2 mix artists and 1 manual pool entry. Guidance never starts the next phase or generation automatically.")}</small>}
        {session.fork_provenance && <Notice tone="info">{copy("条件を継承したforkです。由来は保存し、異なるモデルやbaseの実測評価は合算しません。", "This fork preserves source provenance. Observations from different models or base prompts are not combined.")}</Notice>}
        {Boolean(session.base_prompts?.length) && <div className="style-tuning-fixed"><strong>{copy("ラウンドのbase prompt", "Round base prompt")} {(session.ranking_base_prompt_index ?? 0) + 1} / {session.base_prompts!.length}</strong><p>{batch?.base_prompt ?? session.base_prompts![session.ranking_base_prompt_index ?? 0]}</p><small>{copy("履歴・ランキング・championはこのbase内の実測です。次の明示生成ではbase", "History, ranking and champion use observations from this base. The next explicit batch uses base")} {(session.next_base_prompt_index ?? 0) + 1} · {session.rated_image_count ?? 0} {copy("枚評価済み", "images rated")}</small></div>}
        {session.capabilities?.atlas_features === false && <small>{copy("この候補には検証済みAtlas特徴がありません。手動領域特徴を使い、Atlasの6軸・PCA16を使用した予測とは区別します。", "This catalog has no verified Atlas features. It uses manual region features; these estimates do not use Atlas’s six axes or PCA16.")}</small>}
        {session.catalog_provenance && typeof session.catalog_provenance.source_url === "string" && /^https:\/\//.test(session.catalog_provenance.source_url) && <details className="style-tuning-details"><summary>{copy("カタログの出典", "Catalog source")}</summary><a href={session.catalog_provenance.source_url} target="_blank" rel="noreferrer">Booru Atlas</a>{typeof session.catalog_provenance.retrieved_at === "string" && <p>{session.catalog_provenance.retrieved_at}</p>}<small>{copy("ライセンス未確認・再配布の許諾は未確認", "License and redistribution permission are unverified")}</small></details>}
        <div className="style-tuning-meta"><strong>{session.model_label}</strong><span>{session.catalog_summary.artist_count} {copy("絵師", "artists")} · {session.catalog_summary.region_count} {copy("領域", "regions")}</span><details className="style-tuning-details"><summary>{copy("固定した条件", "Fixed comparison settings")}</summary><p>{session.fixed_settings.prompt}</p><p>Negative: {session.fixed_settings.negative_prompt || "—"}</p><p>{session.fixed_settings.size_preset_id} · {Object.entries(session.fixed_settings.generation_settings).map(([key, value]) => `${key}: ${String(value)}`).join(" · ")}</p></details></div>
        {batch ? <>
          <div className="style-tuning-batch" aria-label={copy("ブラインドbatch比較", "Blind batch comparison")}>{batch.slots.map((slot, index) => <article key={slot.slot_id} className="style-tuning-side" data-active={activeSlot === index} tabIndex={0} aria-label={copy(`画像 ${index + 1}`, `Image ${index + 1}`)} onFocus={() => setActiveSlot(index)} onPointerDown={() => setActiveSlot(index)}><header>{copy(`画像 ${index + 1}`, `Image ${index + 1}`)}<span>{copy(slot.image_url ? "表示順はランダム" : "画像未完了", slot.image_url ? "Random display order" : "Image incomplete")}</span></header><BlindImage key={`${batch.batch_id}:${slot.slot_id}:${mediaRefresh}`} side={copy(`画像 ${index + 1}`, `Image ${index + 1}`)} image={slot} loadAssetMedia={loadAssetMedia} ja={ja} /><StarRating side={copy(`画像 ${index + 1}`, `Image ${index + 1}`)} value={ratings[slot.slot_id] ?? 0} disabled={!batchReady || !slot.image_url || busy || stale} onChange={value => setRatings(previous => ({ ...previous, [slot.slot_id]: value || null }))} ja={ja} allowUnrated />{slot.reveal && <details className="style-tuning-details style-tuning-slot-reveal"><summary>{copy("評価後のタグ", "Rated tags")}</summary><p>Positive: {slot.reveal.positive_tags || "—"}</p><p>Negative: {slot.reveal.negative_tags || "—"}</p><small>Seed: {slot.reveal.seed}</small></details>}</article>)}</div>
          {batch.status === "generating" && <Notice tone="info" role="status">{batch.can_resume ? copy("未投入slotがあります。受付済みRunを保ち、費用を確認して未投入分だけ再開できます。", "Some slots are unsubmitted. Keep accepted Runs and explicitly resume only missing slots after confirming cost.") : copy("このbatchを生成中です。reload後も同じbatchを復元します。次のbatchは自動生成しません。", "Generating this batch. Reload restores the same batch. No next batch is generated automatically.")}</Notice>}
          {batch.status === "failed" && <Notice tone="warning">{copy("途中失敗の画像と状態を保持しています。完成した画像だけ評価でき、失敗画像は評価なしにします。受付済みRunは再送しません。", "Partial results and failures are preserved. Rate completed images; failed slots stay unrated. Accepted Runs are not resubmitted.")}</Notice>}
          <div className="style-tuning-actions"><Button variant="primary" disabled={!batchReady || busy || stale} onClick={saveBatchRatings}>{copy("評価を保存", "Save ratings")}</Button><Button disabled={!batchCanSkip || busy || stale} onClick={skipBatch}>{copy("スキップ", "Skip")}</Button><Button disabled={!session.can_undo || busy || stale || batch.status === "generating"} onClick={() => void run(() => apiClient.undo(session.session_id, mutation()))}>{copy("評価を戻す", "Undo rating")}</Button></div>
        </> : pair ? <>
          <div className="style-tuning-pair" aria-label={copy("ブラインド比較", "Blind comparison")}>{(["left", "right"] as const).map(side => <article key={side} className="style-tuning-side"><header>{side === "left" ? copy("左", "Left") : copy("右", "Right")}</header><BlindImage key={`${pair.pair_id}:${side}:${mediaRefresh}`} side={side} image={pair[side]} loadAssetMedia={loadAssetMedia} ja={ja} /><StarRating side={side} value={side === "left" ? left : right} disabled={!ready || busy || stale} onChange={side === "left" ? setLeft : setRight} ja={ja} /></article>)}</div>
          {pair.status === "generating" && <Notice tone="info" role="status">{pair.can_resume ? copy("片側がまだ投入されていません。受付済みの画像を保ったまま「未投入分を再開」で続けられます。", "One side has not been submitted. Resume the unsubmitted side without resending accepted work.") : copy("この2枚を生成中です。閉じても進捗は保存されます。次のペアは自動生成しません。", "Generating this pair. You can close and return later. No next pair is generated automatically.")}</Notice>}
          {pair.status === "failed" && <Notice tone="warning">{pair.can_resume ? copy("生成が完了しませんでした。既存画像を残して、未送信分を明示的に再開できます。", "This pair did not finish. Existing images are kept; you can explicitly submit the missing side.") : copy("生成に失敗しました。このRunは再送しません。スキップして次の比較へ進めます。", "Generation failed. This Run will not be resubmitted. Skip to move on to a new comparison.")}</Notice>}
          {pair.reveal && <details className="style-tuning-details style-tuning-reveal"><summary>{copy("評価した絵師タグを表示", "Reveal rated artist tags")}</summary><p>{copy("左", "Left")}: {pair.reveal.left_tags}</p><p>{copy("右", "Right")}: {pair.reveal.right_tags}</p><small>Seed: {pair.reveal.seed}</small></details>}
          <div className="style-tuning-actions"><Button variant="primary" disabled={!ready || !left || !right || busy || stale} onClick={() => void run(() => apiClient.ratePair(session.session_id, { ...mutation(), pair_id: pair.pair_id, left, right }))}>{copy("評価を保存", "Save ratings")}</Button><Button disabled={!pending || pair.status === "generating" || busy || stale} onClick={() => void run(() => apiClient.skipPair(session.session_id, { ...mutation(), pair_id: pair.pair_id }))}>{copy("スキップ", "Skip")}</Button><Button disabled={!session.can_undo || busy || stale || pair.status === "generating"} onClick={() => void run(() => apiClient.undo(session.session_id, mutation()))}>{copy("評価を戻す", "Undo rating")}</Button></div>
        </> : <div className="style-tuning-empty"><strong>{bayesian ? copy("最初のbatchを評価しましょう", "Rate your first batch") : copy("最初の2枚を比べましょう", "Compare your first two images")}</strong></div>}
        <div className="style-tuning-generation">{bayesian && <SelectMenu ariaLabel={copy("今回のbatch枚数", "Batch size")} value={String(Math.max(session.phase === "mix" || session.phase === "manual" ? 2 : 1, batchSize))} disabled={!canGenerate || Boolean(current?.can_resume)} options={Array.from({ length: 10 }, (_, index) => index + 1).filter(value => (session.phase !== "mix" && session.phase !== "manual") || value >= 2).map(value => ({ value: String(value), label: copy(`${value}枚`, `${value} images`) }))} onValueChange={value => { setBatchSize(Number(value)); setAcceptMetered(false); }} />}
          <p>{draft?.costNotice ?? (bayesian ? copy("今回の1batchだけ生成します。NovelAIの設定・契約により、選択枚数分のAnlasを消費する場合があります。", "Generate only this batch. The selected number of images may consume Anlas depending on your NovelAI settings and plan.") : copy("1回の操作で最大2枚。NovelAIの設定・契約によりAnlasを消費する場合があります。", "Each action generates up to two images. Anlas may be consumed depending on your NovelAI settings and plan."))}</p><Checkbox checked={acceptMetered} disabled={!canGenerate} onChange={event => setAcceptMetered(event.target.checked)} label={bayesian ? copy(`今回の${current?.can_resume ? "未投入分" : `${Math.max(session.phase === "mix" || session.phase === "manual" ? 2 : 1, batchSize)}枚`}でAnlasを消費する場合も生成を許可する`, "Allow Anlas consumption for this batch if needed") : copy("今回の2枚でAnlasを消費する場合も生成を許可する", "Allow Anlas consumption for this pair if needed")} /><Button variant="primary" loading={busy} disabled={!canGenerate || (session.requires_metered_confirmation !== false && !acceptMetered)} onClick={generate}>{current?.can_resume ? copy("未投入分を再開", "Resume unsubmitted images") : bayesian ? copy("今回のbatchを生成", "Generate this batch") : copy("次の2枚を生成", "Generate next two images")}</Button></div>
        <div className="style-tuning-results"><div className="style-tuning-actions">{sessionPhases.indexOf(session.phase) < sessionPhases.length - 1 && <Button disabled={pending || busy || stale || (!bayesian && !session.rated_count) || (session.phase === "mix" && !session.manual_pool?.length)} onClick={() => void run(() => apiClient.setPhase(session.session_id, { ...mutation(), phase: sessionPhases[sessionPhases.indexOf(session.phase) + 1] }))}>{copy("次のフェーズへ", "Next phase")} · {phaseLabel(sessionPhases[sessionPhases.indexOf(session.phase) + 1])}</Button>}{(exportTags || negativeTags) && <><Button onClick={() => { void navigator.clipboard.writeText(exportTags).then(() => setNotice(copy("Positiveタグをコピーしました", "Positive tags copied."))).catch(() => setError(copy("コピーできません。下のタグを選択してコピーしてください。", "Copy unavailable. Select and copy the tags below."))); }}>{copy("NAIタグをコピー", "Copy NAI tags")}</Button>{negativeTags && <Button onClick={() => { void navigator.clipboard.writeText(negativeTags).then(() => setNotice(copy("Negativeタグをコピーしました", "Negative tags copied."))).catch(() => setError(copy("コピーできません。下のタグを選択してコピーしてください。", "Copy unavailable. Select and copy the tags below."))); }}>{copy("Negativeタグをコピー", "Copy negative tags")}</Button>}<Button onClick={() => negativeTags ? onUseTags(exportTags, negativeTags) : onUseTags(exportTags)}>{copy("Createに使う", "Use in Create")}</Button></>}</div>
          {exportTags && <p className="style-tuning-export">Positive: {exportTags}</p>}{negativeTags && <p className="style-tuning-export">Negative: {negativeTags}</p>}
          {session.phase === "mix" && bayesian && !session.manual_pool?.length && <small>{copy("第4段階へ進むには手動poolが1件必要です。「条件を編集 / fork」で追加します。", "Phase 4 requires at least one manual candidate. Add one with Edit conditions / fork.")}</small>}
          {session.champions && <details className="style-tuning-details"><summary>{copy("段階別のchampion", "Champions by phase")}</summary>{(["mix", "manual"] as const).map(phase => <div key={phase}><strong>{phaseLabel(phase)}</strong><p>Positive: {session.champions?.[phase]?.positive_tags ?? session.champions?.[phase]?.tags ?? copy("未評価", "Unrated")}</p><p>Negative: {session.champions?.[phase]?.negative_tags || "—"}</p></div>)}</details>}
          {apiClient.savePreset && <section className="style-tuning-presets" aria-label={copy("このprofileのpreset", "Presets for this profile")}><div className="style-tuning-actions"><Field label={copy("保存するpreset名", "Save preset as")} htmlFor="style-save-preset"><Input id="style-save-preset" value={savedPresetName} maxLength={120} disabled={busy} onChange={event => setSavedPresetName(event.target.value)} /></Field><Button disabled={!savedPresetName.trim() || (!exportTags && !negativeTags) || busy || stale} onClick={() => void run(() => apiClient.savePreset!(session.session_id, { ...mutation(), name: savedPresetName.trim() }))}>{copy("タグpresetを保存", "Save tag preset")}</Button></div><small>{copy("同名presetは置換されます。", "The same name replaces the saved preset.")}</small>{(session.presets ?? []).map(preset => <div key={preset.preset_id} className="style-tuning-preset"><strong>{preset.name}</strong><small>{phaseLabel(preset.phase)} · {copy("出典revision", "Source revision")} {preset.source_revision ?? "—"}</small><p className="style-tuning-export">Positive: {preset.positive_tags || "—"}</p><p className="style-tuning-export">Negative: {preset.negative_tags || "—"}</p><div className="style-tuning-actions"><Button onClick={() => { void navigator.clipboard.writeText(preset.positive_tags).then(() => setNotice(copy("Positiveタグをコピーしました", "Positive tags copied."))).catch(() => setError(copy("コピーできません", "Copy unavailable."))); }}>{copy("Positiveをコピー", "Copy positive")}</Button>{preset.negative_tags && <Button onClick={() => { void navigator.clipboard.writeText(preset.negative_tags).then(() => setNotice(copy("Negativeタグをコピーしました", "Negative tags copied."))).catch(() => setError(copy("コピーできません", "Copy unavailable."))); }}>{copy("Negativeをコピー", "Copy negative")}</Button>}<Button onClick={() => preset.negative_tags ? onUseTags(preset.positive_tags, preset.negative_tags) : onUseTags(preset.positive_tags)}>{copy("presetをCreateへ追加", "Add preset to Create")}</Button></div></div>)}</section>}
          {Boolean(session.rankings.length) && <details className="style-tuning-details"><summary>{copy("これまでの好み", "Preference so far")}</summary><ol className="style-tuning-rankings">{session.rankings.slice(0, 20).map((row, index) => <li key={row.artist_id ?? index}><strong>{row.tag ?? row.artist_id}</strong>{bayesian ? <span>{row.evaluated === false ? copy("未評価", "Unrated") : copy("実測", "Observed")}{typeof row.mean_stars === "number" ? ` ★${row.mean_stars.toFixed(2)}` : ""}{typeof row.predicted_stars === "number" ? ` · ${copy("推定", "Estimate")} ★${row.predicted_stars.toFixed(2)}` : ""}{typeof row.lower_stars === "number" && typeof row.upper_stars === "number" ? ` · 95% ${row.lower_stars.toFixed(2)}–${row.upper_stars.toFixed(2)}` : typeof row.uncertainty === "number" ? ` · σ ${row.uncertainty.toFixed(2)}` : ""}</span> : typeof row.score === "number" ? <span> · {row.score.toFixed(2)}</span> : null}</li>)}</ol>{bayesian && <small>{copy("未評価候補の推定は画風品質の実測ではありません。混合・手動poolの評価は個人絵師の学習へ混ぜません。", "Unrated estimates are not measured image quality. Mix and manual ratings do not train individual artist preferences.")}</small>}</details>}
          {apiClient.getHistory && <details className="style-tuning-details" onToggle={event => setHistoryOpen(event.currentTarget.open)}><summary>{copy("profileの評価履歴", "Profile rating history")}</summary>{history ? <ol>{history.map((row, index) => <StyleHistoryEntry key={String(row.batch_id ?? row.pair_id ?? index)} row={row} ja={ja} />)}</ol> : <p>{copy("履歴を読込中…", "Loading history…")}</p>}</details>}
          {session.feature_manifest && <details className="style-tuning-details"><summary>{copy("再計算のためのモデル版と特徴定義", "Model version and feature definition for replay")}</summary><pre>{JSON.stringify(session.feature_manifest, null, 2)}</pre></details>}
        </div>
      </>}
    </div>
  </Dialog>;
}
