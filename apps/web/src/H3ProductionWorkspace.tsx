import { StudioIcon } from "./StudioIcon";
import { useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, Card, Field, InlineHelp, Input, Notice, Panel, Select, Tabs, Textarea } from "./components/ui";
import { useProtectedMedia } from "./Gallery";
import type { LibraryAsset } from "./api/coreTypes";
import { asDraft, newScene, operationKey, sameDraft } from "./api/h3ProductionClient";
import type { H3ProductionClient, H3SceneTemplate, H3SceneTemplateCandidate, NativeReview, Production, ProductionDraft, ProductionProfile, ProductionReference, ProductionRun, ProductionScene, Readiness, ReferenceCategory, RefModArtifact, RefModVariant, ReviewAction, RuntimeState } from "./api/h3ProductionClient";
import { buildPrevisH3ProductionDraft, samePrevisH3ProfileSnapshot, previsH3ReferenceInput, supportsPrevisVideoReference, validH3OutputFrameCount, type PrevisH3ProductionHandoff } from "./api/previsH3ProductionHandoff";
import "./H3ProductionWorkspace.css";

const categories: ReferenceCategory[] = ["character", "outfit", "style", "image", "video", "audio"];
const emptyRuntime: RuntimeState = { authority: "context_loop", reviews: [], checkpoints: [] };
const blank = (): ProductionDraft => ({ title: "Untitled production", brief: "", profile_id: "", scenes: [newScene()] });
const errorText = (error: unknown) => error instanceof Error ? error.message : "操作を完了できませんでした。";
const titleCase = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
const refmodLabel = (variant: RefModVariant) => variant === "full" ? "Full" : "Compressed";
const refmodStatus: Record<RefModArtifact["status"], string> = { pending: "作成待ち", running: "作成中", succeeded: "作成済み", failed: "作成失敗", cancelled: "キャンセル済み", submission_uncertain: "受付確認が必要" };
const refmodInProgress = (artifact: RefModArtifact) => artifact.status === "pending" || artifact.status === "running";
const sameRefModSource = (artifact: RefModArtifact, reference: ProductionReference, revision = reference.revision) => artifact.source_reference_id === reference.id && artifact.source_reference_revision === revision && artifact.source_asset_id === reference.asset_id && artifact.source_checksum === reference.checksum;

function RefModDetails({ artifact }: { artifact: RefModArtifact }) {
  return <details><summary>{refmodLabel(artifact.variant)}の作成履歴</summary><dl className="h3-production-pins">
    <div><dt>RefMod ID / revision</dt><dd>{artifact.refmod_id} / {artifact.revision}</dd></div>
    <div><dt>作成Profile</dt><dd>{artifact.profile_id}</dd></div>
    <div><dt>Profile checksum</dt><dd><code>{artifact.profile_checksum}</code></dd></div>
    <div><dt>元Reference / revision</dt><dd>{artifact.source_reference_id} / {artifact.source_reference_revision}</dd></div>
    <div><dt>元画像checksum</dt><dd><code>{artifact.source_checksum}</code></dd></div>
    {artifact.run_id && <div><dt>Run ID</dt><dd>{artifact.run_id}</dd></div>}
    {artifact.sha256 && <div><dt>RefMod checksum</dt><dd><code>{artifact.sha256}</code></dd></div>}
    {artifact.byte_size !== null && <div><dt>サイズ</dt><dd>{artifact.byte_size.toLocaleString()} bytes</dd></div>}
    <div><dt>作成日時</dt><dd>{new Date(artifact.created_at).toLocaleString()}</dd></div>
    {artifact.error_code && <div><dt>エラーコード</dt><dd>{artifact.error_code}</dd></div>}
  </dl></details>;
}

function RunDetails({ run }: { run: ProductionRun }) {
  if (!run.run_id && !run.output_version_id && !run.references?.length) return null;
  return <details><summary>実行履歴</summary><dl className="h3-production-pins">
    {run.run_id && <div><dt>Run ID</dt><dd>{run.run_id}</dd></div>}
    {run.output_version_id && <div><dt>OutputVersion</dt><dd>{run.output_version_id}</dd></div>}
    {run.references?.map((reference,index) => <div key={reference.reference_id}><dt>参照 {index + 1} · {reference.refmod ? `${refmodLabel(reference.refmod.variant)} RefMod` : "元Reference"}</dt><dd>
      <div>Reference: {reference.reference_id} / {reference.revision}</div>
      <div>元Asset checksum: <code>{reference.checksum}</code></div>
      {reference.refmod && <><div>RefMod: {reference.refmod.refmod_id} / {reference.refmod.revision}</div><div>RefMod checksum: <code>{reference.refmod.sha256}</code></div></>}
    </dd></div>)}
  </dl></details>;
}

function Media({ route, type = "video", api, label }: { route?: string; type?: "image" | "video" | "audio"; api: H3ProductionClient; label: string }) {
  const media = useProtectedMedia(route, api.media);
  return <div className="h3-production-media" aria-label={label}>
    {media.loading ? <p role="status">Previewを読み込んでいます。</p> : media.error ? <Notice tone="warning">Previewを取得できません。<Button onClick={media.retry}>Retry preview</Button></Notice> : media.url
      ? <>{type === "image" ? <img src={media.url} alt={label} /> : type === "audio" ? <audio src={media.url} controls preload="metadata" /> : <video src={media.url} controls playsInline preload="metadata" />}<a href={media.url} download={type === "video" ? "h3-preview.mp4" : "reference"}>Download</a></>
      : <div className="h3-production-empty"><strong>{label}</strong><p>Sceneを生成すると、ここで映像と音声を確認できます。</p></div>}
  </div>;
}

function ProductionThumbnail({ assetId, imageRoute, api, label }: { assetId?: string; imageRoute?: string; api: H3ProductionClient; label: string }) {
  const thumbnail = useProtectedMedia(assetId ? `/api/v1/assets/${assetId}/thumbnail` : undefined, api.media);
  const original = useProtectedMedia(thumbnail.error ? imageRoute : undefined, api.media);
  const media = original.url ? original : thumbnail;
  return <span className="production-thumbnail">{media.url ? <img src={media.url} alt="" /> : <StudioIcon name="video" />}<span className="sr-only">{label}</span></span>;
}

function ReviewCard({ review, productionId, api, busy, editablePrompt, onAction }: { review: NativeReview; productionId: string; api: H3ProductionClient; busy: boolean; editablePrompt: boolean; onAction: (action: ReviewAction, prompt: string, seed: string) => void }) {
  const [prompt, setPrompt] = useState(review.prompt);
  const [seed, setSeed] = useState(review.seed);
  return <Card className="h3-production-review">
    <header><h3>Scene {review.scene_index} · Review</h3><Badge tone="warning">Waiting for decision</Badge></header>
    <Media api={api} route={review.has_preview ? `/api/v1/h3-productions/${productionId}/previews/${review.review_id}` : undefined} label="Review preview" />
    <Field label="Retry prompt" htmlFor={`review-prompt-${review.review_id}`}><Textarea id={`review-prompt-${review.review_id}`} rows={5} value={prompt} onChange={e => { if (editablePrompt) setPrompt(e.target.value); }} readOnly={!editablePrompt} disabled={busy || !review.actionable} /></Field>
    {!editablePrompt && <p className="studio-field-hint">Context Loop 0.7のReviewではPromptは固定です。変更はFork後のScene Promptで行います。</p>}
    <Field label="Seed" htmlFor={`review-seed-${review.review_id}`} hint="64bit整数は文字列として保持します。RerollはRuntime側で新しいseedを選びます。"><Input id={`review-seed-${review.review_id}`} inputMode="numeric" value={seed} onChange={e => setSeed(e.target.value)} disabled={busy || !review.actionable} /></Field>
    <div className="h3-production-actions">
      <Button variant="primary" disabled={busy || !review.actionable} onClick={() => onAction("approve", prompt, seed)}>Approve</Button>
      <Button disabled={busy || !review.actionable} onClick={() => onAction("retry", prompt, seed)}>Retry same seed</Button>
      <Button disabled={busy || !review.actionable} onClick={() => onAction("reroll", prompt, seed)}>Reroll</Button>
      <Button disabled={busy || !review.actionable} onClick={() => onAction("stop", prompt, seed)}>Accept & stop</Button>
    </div>
    {review.candidate_batch && <Notice tone="warning">Runtime側で候補バッチを処理中です。完了するまで、この画面から競合する操作を送信しません。</Notice>}
    <p className="studio-field-hint">ApproveはこのSceneを採用します。Retryは新しいStudio Runを作らず、Context Loopの同じReviewへ指示します。</p>
  </Card>;
}

export interface H3ProductionWorkspaceProps { onOpenAssistant?: () => void; api: H3ProductionClient; assets?: LibraryAsset[]; onRunStarted?: (id: string) => void; onOpenLibrary?: () => void; onOpenGallery?: () => void; previsHandoff?: PrevisH3ProductionHandoff; }
const clientKeys = new WeakMap<H3ProductionClient, number>();
let nextClientKey = 0;
export function H3ProductionWorkspace(props: H3ProductionWorkspaceProps) {
  if (!clientKeys.has(props.api)) clientKeys.set(props.api, ++nextClientKey);
  // A scope/client switch unmounts the entire document, including async
  // action closures. An old Project response cannot overwrite the new one.
  return <ProductionBody key={clientKeys.get(props.api)} {...props} />;
}

function ProductionBody({ api, assets = [], onRunStarted, onOpenLibrary, onOpenGallery, onOpenAssistant, previsHandoff }: H3ProductionWorkspaceProps) {
  const [productions, setProductions] = useState<Production[]>([]);
  const [document, setDocument] = useState<Production>();
  const [draft, setDraft] = useState<ProductionDraft>(blank);
  const [sceneTemplates, setSceneTemplates] = useState<H3SceneTemplate[]>([]);
  const [sceneTemplateId, setSceneTemplateId] = useState("");
  const [sceneTemplateDetail, setSceneTemplateDetail] = useState<H3SceneTemplate>();
  const [sceneTemplateName, setSceneTemplateName] = useState("");
  const [sceneTemplateError, setSceneTemplateError] = useState("");
  const [sceneTemplateCandidates, setSceneTemplateCandidates] = useState<H3SceneTemplateCandidate[]>([]);
  const [sceneTemplateCandidateId, setSceneTemplateCandidateId] = useState("");
  const [sceneTemplateCandidateError, setSceneTemplateCandidateError] = useState("");
  const [references, setReferences] = useState<ProductionReference[]>([]);
  const [refmods, setRefMods] = useState<RefModArtifact[]>([]);
  const [refmodProfileId, setRefModProfileId] = useState<string>();
  const [refmodError, setRefModError] = useState("");
  const [refmodsLoaded, setRefModsLoaded] = useState(false);
  const [gate, setGate] = useState<Readiness>({ ready: false, profiles: [], issues: [] });
  const [runtime, setRuntime] = useState<RuntimeState>(emptyRuntime);
  const [sceneId, setSceneId] = useState("");
  const [tab, setTab] = useState<"storyboard" | "references" | "review" | "runtime">("storyboard");
  const [sceneTab, setSceneTab] = useState<"scene" | "takes" | "history">("scene");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState<ReferenceCategory | "all">("all");
  const [assetId, setAssetId] = useState("");
  const [refTitle, setRefTitle] = useState("");
  const [refCategory, setRefCategory] = useState<ReferenceCategory>("character");
  const [refTags, setRefTags] = useState("");
  const [refNotes, setRefNotes] = useState("");
  const [previewReference, setPreviewReference] = useState<ProductionReference>();
  const [previsProfileId, setPrevisProfileId] = useState("");
  const [previsProfileSnapshot, setPrevisProfileSnapshot] = useState<ProductionProfile>();
  const [previsOutputFrameCount, setPrevisOutputFrameCount] = useState<number>();
  const [previsHandoffSaved, setPrevisHandoffSaved] = useState<{ productionId: string; referenceId: string; profileId: string; profileChecksum: string; workflowHash: string; readiness: Readiness }>();
  const [takeA, setTakeA] = useState<string>();
  const [takeB, setTakeB] = useState<string>();
  const epoch = useRef(0);
  const refmodEpoch = useRef(0);
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const actionLock = useRef(false);
  const operationKeys = useRef(new Map<string, string>());
  const keyFor = (signature: string) => {
    const existing = operationKeys.current.get(signature);
    if (existing) return existing;
    const key = operationKey(); operationKeys.current.set(signature, key); return key;
  };
  const dirty = !document || !sameDraft(draft, asDraft(document));
  const scene = draft.scenes.find(s => s.scene_id === sceneId) ?? draft.scenes[0];
  const sceneIndex = scene ? draft.scenes.indexOf(scene) : -1;
  useEffect(() => { setTakeA(undefined); setTakeB(undefined); setPreviewReference(undefined); }, [scene?.scene_id]);
  useEffect(() => { setPrevisProfileId(""); setPrevisProfileSnapshot(undefined); setPrevisOutputFrameCount(undefined); setPrevisHandoffSaved(undefined); }, [previsHandoff?.source_stage_id, previsHandoff?.asset_checksum]);
  const profile = gate.profiles.find(p => p.profile_id === draft.profile_id);
  const liveVideoProductionProfiles = gate.profiles.filter(supportsPrevisVideoReference);
  const livePrevisProfile = liveVideoProductionProfiles.find(item => item.profile_id === previsProfileId);
  const previsOutputFrameLengths = livePrevisProfile?.frame_lengths ?? [];
  const refmodProfile = gate.profiles.find(p => p.profile_id === (refmodProfileId ?? draft.profile_id));
  const locked = Boolean(document?.published);
  const runs = document?.runs ?? [];
  const sceneTakes = runs.filter(run => run.scene_id === scene?.scene_id && run.status === "succeeded").flatMap(run => run.output_asset_ids.map(assetId => ({ assetId, run })));
  const sceneOutput = [...runs].reverse().find(run => run.scene_id === scene?.scene_id && run.status === "succeeded" && run.output_asset_ids.length)?.output_asset_ids[0];
  const active = runs.some(r => r.submission_uncertain || !["succeeded", "failed", "cancelled", "quarantined"].includes(r.status));
  const ready = gate.ready && !dirty && !busy && !active;
  const templatesAvailable = typeof api.sceneTemplates === "function" && typeof api.getSceneTemplate === "function" && typeof api.saveSceneTemplate === "function" && typeof api.applySceneTemplate === "function";
  const candidatesAvailable = typeof api.sceneTemplateCandidates === "function" && typeof api.importSceneTemplateCandidate === "function";
  const templateLocked = busy || active || locked;
  const selectedSceneTemplateCandidate = sceneTemplateCandidates.find(candidate => candidate.candidate_id === sceneTemplateCandidateId);
  const filtered = useMemo(() => references.filter(r => (category === "all" || r.category === category) && `${r.title} ${r.tags.join(" ")} ${r.notes}`.toLowerCase().includes(search.toLowerCase())), [references, category, search]);
  const refmodsActive = refmods.some(refmodInProgress);
  const refmodsNeeded = tab === "references" || tab === "runtime" || draft.scenes.some(s => s.references.some(r => r.refmod_id));

  function adopt(next: Production) {
    if (!mounted.current) return;
    setDocument(next); setDraft(asDraft(next)); setSceneId(next.scenes[0]?.scene_id ?? ""); setRuntime(emptyRuntime); setTakeA(undefined); setTakeB(undefined);
    const url = new URL(window.location.href); url.searchParams.set("h3Production", next.id); window.history.replaceState(window.history.state, "", url);
    setProductions(rows => [next, ...rows.filter(x => x.id !== next.id)]);
  }
  async function perform(work: () => Promise<void>) {
    if (actionLock.current) return;
    actionLock.current = true; setBusy(true); setError(""); setMessage("");
    try { await work(); } catch (reason) { setError(errorText(reason)); } finally { actionLock.current = false; setBusy(false); }
  }
  useEffect(() => {
    const current = ++epoch.current;
    setDocument(undefined); setDraft(blank()); setRuntime(emptyRuntime); setError("");
    setSceneTemplates([]); setSceneTemplateId(""); setSceneTemplateDetail(undefined); setSceneTemplateError(""); setSceneTemplateCandidates([]); setSceneTemplateCandidateId(""); setSceneTemplateCandidateError("");
    Promise.all([api.list(), api.references(), api.readiness()]).then(async ([rows, refs, initialGate]) => {
      if (epoch.current !== current) return;
      setProductions(rows); setReferences(refs); setGate(initialGate);
      const id = new URLSearchParams(window.location.search).get("h3Production");
      if (id && rows.some(row => row.id === id)) {
        const next = await api.get(id);
        if (epoch.current === current) adopt(next);
      }
    }).catch(reason => { if (epoch.current === current) setError(errorText(reason)); });
    if (typeof api.sceneTemplates === "function") {
      api.sceneTemplates().then(rows => {
        if (epoch.current !== current) return;
        setSceneTemplates(rows); setSceneTemplateError("");
      }).catch(reason => {
        if (epoch.current === current) setSceneTemplateError(errorText(reason));
      });
    }
    return () => { epoch.current = current + 1; };
  }, [api]);
  useEffect(() => {
    if (!document?.id) return;
    const id = document.id;
    let alive = true;
    api.readiness(id).then(next => { if (alive) setGate(next); }).catch(reason => { if (alive) setError(errorText(reason)); });
    return () => { alive = false; };
  }, [api, document?.id, document?.revision]);
  useEffect(() => {
    if (!refmodsNeeded && !refmodsActive) return;
    let alive = true, polling = false;
    const update = async () => {
      if (polling || window.document.visibilityState === "hidden") return;
      polling = true;
      const current = ++refmodEpoch.current;
      try {
        const rows = await api.refmods();
        if (alive && current === refmodEpoch.current) { setRefMods(rows); setRefModsLoaded(true); setRefModError(""); }
      } catch (reason) { if (alive && current === refmodEpoch.current) setRefModError(errorText(reason)); }
      finally { polling = false; }
    };
    void update();
    const timer = refmodsActive ? window.setInterval(() => { void update(); }, 2000) : undefined;
    window.document.addEventListener("visibilitychange", update);
    return () => { alive = false; window.clearInterval(timer); window.document.removeEventListener("visibilitychange", update); };
  }, [api, tab, refmodsNeeded, refmodsActive]);
  useEffect(() => {
    if (!document?.id || !document.published) return;
    const id = document.id;
    let alive = true, polling = false;
    const refresh = async () => {
      if (polling || window.document.visibilityState === "hidden") return;
      polling = true;
      try {
        const [next, state] = await Promise.allSettled([api.get(id), api.runtime(id)]);
        if (alive) {
          if (next.status === "fulfilled") setDocument(old => old?.id === id ? { ...old, runs: next.value.runs, published: next.value.published } : old);
          else setError(errorText(next.reason));
          if (state.status === "fulfilled") setRuntime(state.value);
          else { setRuntime(emptyRuntime); setError(errorText(state.reason)); }
        }
      } catch (reason) { if (alive) setError(errorText(reason)); }
      finally { polling = false; }
    };
    void refresh(); const timer = window.setInterval(() => { void refresh(); }, 5000);
    return () => { alive = false; window.clearInterval(timer); };
  }, [api, document?.id, document?.published]);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => { event.preventDefault(); event.returnValue = ""; };
    window.addEventListener("beforeunload", warn); return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  function editScene(patch: Partial<ProductionScene>) {
    if (locked || !scene) return;
    setDraft(old => ({ ...old, scenes: old.scenes.map(s => s.scene_id === scene.scene_id ? { ...s, ...patch } : s) }));
  }
  function receiveRefMod(artifact: RefModArtifact) {
    if (!mounted.current) return;
    ++refmodEpoch.current;
    setRefMods(rows => [artifact, ...rows.filter(row => row.refmod_id !== artifact.refmod_id)]);
  }
  const createRefMod = (reference: ProductionReference, variant: RefModVariant) => void perform(async () => {
    if (!refmodsLoaded || refmodError || !refmodProfile?.refmod_creation || !reference.mime_type.startsWith("image/")) return;
    const input = { source_reference_id: reference.id, source_reference_revision: reference.revision, variant, profile_id: refmodProfile.profile_id };
    const signature = JSON.stringify(["refmod", input]);
    const artifact = await api.createRefMod({ ...input, idempotency_key: keyFor(signature) });
    receiveRefMod(artifact); operationKeys.current.delete(signature);
    if (artifact.run_id && mounted.current) onRunStarted?.(artifact.run_id);
    if (mounted.current) setMessage(`${refmodLabel(variant)} RefModの作成状態を登録しました。作成済みになるとSceneで選択できます。`);
  });
  function moveScene(delta: number) {
    if (locked || sceneIndex + delta < 0 || sceneIndex + delta >= draft.scenes.length) return;
    const scenes = [...draft.scenes]; [scenes[sceneIndex], scenes[sceneIndex + delta]] = [scenes[sceneIndex + delta], scenes[sceneIndex]]; setDraft({ ...draft, scenes });
  }
  const submit = (action: "generate" | "resume" | "assemble") => void perform(async () => {
    if (!document || dirty) throw new Error("計画を保存してから生成してください。");
    const selected = action === "assemble" ? undefined : scene?.scene_id;
    const signature = JSON.stringify([document.id, document.revision, action, selected]);
    const next = await api.command(document.id, action, document.revision, selected, keyFor(signature));
    setDocument(next); operationKeys.current.delete(signature);
    const last = next.runs?.at(-1); if (last?.run_id && mounted.current) onRunStarted?.(last.run_id);
    setMessage("既存Queueへ投入しました。ReviewとcheckpointはRuntimeから取得します。");
  });
  const refresh = () => void perform(async () => {
    if (refmodsNeeded || refmodsActive) { const rows = await api.refmods(); if (mounted.current) { ++refmodEpoch.current; setRefMods(rows); setRefModsLoaded(true); setRefModError(""); } }
    if (!document) { setGate(await api.readiness()); setProductions(await api.list()); return; }
    const next = await api.get(document.id); setDocument(old => old ? { ...old, runs: next.runs, published: next.published } : old);
    setGate(await api.readiness(document.id)); if (next.published) setRuntime(await api.runtime(document.id));
  });
  const savePrevisHandoff = (profileId: string, outputFrameCount: number) => void perform(async () => {
    if (!previsHandoff || previsHandoffSaved || !previsProfileSnapshot || profileId !== previsProfileSnapshot.profile_id) return;
    const currentGate = await api.readiness();
    if (mounted.current) setGate(currentGate);
    const selectedProfile = currentGate.profiles.find(item => item.profile_id === profileId);
    if (!selectedProfile || !supportsPrevisVideoReference(selectedProfile)
        || !samePrevisH3ProfileSnapshot(previsProfileSnapshot, selectedProfile)) {
      throw new Error("選択済みprofileのchecksum/workflow/video slotがlive public readbackで変わりました。上書きせずprofileを再選択してください。");
    }
    if (!validH3OutputFrameCount(outputFrameCount, selectedProfile)) {
      throw new Error("出力Scene尺を現在のselected live profileから選択してください。入力動画は変更していません。");
    }

    const currentReferences = await api.references();
    const sameAsset = currentReferences.filter(reference => reference.asset_id === previsHandoff.asset_id);
    if (sameAsset.some(reference => reference.category !== "video"
        || reference.checksum.toLowerCase() !== previsHandoff.asset_checksum.toLowerCase()
        || reference.mime_type !== previsHandoff.asset_mime_type)) {
      throw new Error("同じAsset IDのH3 Referenceが別media/checksumで登録されています。上書きせずhandoffを停止しました。");
    }
    const stageMarker = `source_stage_id=${previsHandoff.source_stage_id}`;
    const sameCandidate = sameAsset.filter(reference => reference.notes.includes(stageMarker));
    if (sameCandidate.length > 1) throw new Error("この候補のvideo Referenceが複数あります。既存状態を変更せずhandoffを停止しました。");
    if (!sameCandidate.length && sameAsset.length) throw new Error("このAssetには別candidateまたはprovenance未照合のReferenceがあります。誤採用を避けて重複作成しません。");
    let reference: ProductionReference | undefined = sameCandidate[0];
    const expectedReference = previsH3ReferenceInput(previsHandoff, selectedProfile);
    if (reference && reference.notes !== expectedReference.notes) {
      throw new Error("既存video Referenceのsource/profile snapshotが現在のhandoffと異なります。上書きせず停止しました。");
    }
    if (!reference) {
      const created = await api.createReference(expectedReference);
      if (created.category !== "video" || created.asset_id !== previsHandoff.asset_id
          || created.checksum.toLowerCase() !== previsHandoff.asset_checksum.toLowerCase()
          || created.mime_type !== previsHandoff.asset_mime_type || created.revision < 1
          || created.notes !== expectedReference.notes) {
        throw new Error("H3 Production video Referenceの保存応答が元Asset pinと一致しません。");
      }
      const readback = await api.references();
      reference = readback.find(item => item.id === created.id);
      if (!reference || reference.category !== "video" || reference.asset_id !== previsHandoff.asset_id
          || reference.checksum.toLowerCase() !== previsHandoff.asset_checksum.toLowerCase()
          || reference.revision !== created.revision || reference.notes !== expectedReference.notes) {
        throw new Error("H3 Production Reference readbackが元Asset/checksum/revisionと一致しません。");
      }
      setReferences(readback);
    }
    if (!reference) throw new Error("H3 video Referenceをreadbackできませんでした。");
    const pinnedReference = reference;

    const nextDraft = buildPrevisH3ProductionDraft(previsHandoff, pinnedReference, outputFrameCount, selectedProfile);
    const existingRows = await api.list();
    const titleCollisions = existingRows.filter(row => row.title === nextDraft.title);
    let saved: Production;
    if (titleCollisions.length) {
      if (titleCollisions.length !== 1) throw new Error("同じpreviz handoff titleの制作が複数あります。既存計画を変更せず停止しました。");
      const existing = await api.get(titleCollisions[0].id);
      if (!sameDraft(asDraft(existing), nextDraft)) throw new Error("同じcandidateの保存済み制作draftが異なる内容です。上書きせず停止しました。");
      saved = existing;
    } else {
      const key = `previs-h3-production:${previsHandoff.source_stage_id.slice(-80)}`;
      const response = await api.save(undefined, nextDraft, 0, key);
      saved = await api.get(response.id);
      if (!sameDraft(asDraft(saved), nextDraft)) throw new Error("H3 Production draft readbackがhandoff内容と一致しません。");
    }

    const savedScene = saved.scenes.find(item => item.scene_id === nextDraft.scenes[0]?.scene_id);
    const savedReference = savedScene?.references.find(item => item.reference_id === pinnedReference.id && item.revision === pinnedReference.revision);
    if (!savedReference || saved.profile_id !== nextDraft.profile_id) {
      throw new Error("保存済みSceneのvideo Reference revisionまたはprofile pinがhandoffと一致しません。");
    }
    adopt(saved);
    const currentReadiness = await api.readiness(saved.id);
    if (mounted.current) {
      setGate(currentReadiness);
      setTab("runtime");
      setPrevisHandoffSaved({ productionId: saved.id, referenceId: pinnedReference.id, profileId: selectedProfile.profile_id, profileChecksum: selectedProfile.checksum, workflowHash: selectedProfile.generation_workflow_hash, readiness: currentReadiness });
      setMessage(currentReadiness.ready
        ? "H3 Production draftとvideo Referenceを保存しました。生成は実行していません。"
        : "H3 Production draftとvideo Referenceを保存しました。Runtime readinessは未完了のままで、生成していません。");
    }
  });
  const refreshSceneTemplates = () => void perform(async () => {
    if (!api.sceneTemplates) return;
    const scope = epoch.current;
    const rows = await api.sceneTemplates();
    if (mounted.current && epoch.current === scope) { setSceneTemplates(rows); setSceneTemplateError(""); }
  });
  const readSceneTemplateCandidates = () => void perform(async () => {
    if (!api.sceneTemplateCandidates || templateLocked) return;
    const scope = epoch.current;
    const rows = await api.sceneTemplateCandidates();
    if (mounted.current && epoch.current === scope) {
      setSceneTemplateCandidates(rows); setSceneTemplateCandidateId(rows[0]?.candidate_id ?? ""); setSceneTemplateCandidateError("");
    }
  });
  const importSceneTemplateCandidate = () => void perform(async () => {
    if (!sceneTemplateCandidateId || !api.importSceneTemplateCandidate || templateLocked) return;
    const candidate = selectedSceneTemplateCandidate;
    if (!candidate) return;
    const currentScene = candidate.candidate_type === "prompt_only" ? scene : undefined;
    if (candidate.candidate_type === "prompt_only" && !currentScene) throw new Error("現在Sceneを選択してください。");
    const scope = epoch.current;
    const next = currentScene
      ? await api.importSceneTemplateCandidate(sceneTemplateCandidateId, { frame_count: currentScene.frame_count, seed: currentScene.seed })
      : await api.importSceneTemplateCandidate(sceneTemplateCandidateId);
    if (!mounted.current || epoch.current !== scope) return;
    setSceneTemplates(rows => [next, ...rows.filter(row => row.preset_id !== next.preset_id)]);
    setSceneTemplateId(next.preset_id); setSceneTemplateDetail(next); setSceneTemplateCandidateError("");
    setMessage("配置済みのH3 Scene Templateを既存Presetへ取り込みました。RuntimeやReferenceは保存していません。");
  });
  const readSceneTemplate = () => void perform(async () => {
    if (!sceneTemplateId || !api.getSceneTemplate) return;
    const scope = epoch.current;
    const next = await api.getSceneTemplate(sceneTemplateId);
    if (mounted.current && epoch.current === scope) { setSceneTemplateDetail(next); setSceneTemplateError(""); }
  });
  const saveSceneTemplate = () => void perform(async () => {
    if (!sceneTemplateName.trim() || !api.saveSceneTemplate || templateLocked || !draft.scenes.length) return;
    const scope = epoch.current;
    const next = await api.saveSceneTemplate({ name: sceneTemplateName.trim(), draft });
    if (!mounted.current || epoch.current !== scope) return;
    setSceneTemplates(rows => [next, ...rows.filter(row => row.preset_id !== next.preset_id)]);
    setSceneTemplateId(next.preset_id); setSceneTemplateDetail(next); setSceneTemplateName(""); setSceneTemplateError("");
    setMessage("H3 Scene Templateを保存しました。RuntimeやReferenceは保存していません。");
  });
  const applySceneTemplate = () => void perform(async () => {
    if (!sceneTemplateId || !api.applySceneTemplate || templateLocked) return;
    if (dirty && !window.confirm("未保存の編集をTemplateで置き換えますか？")) return;
    const scope = epoch.current;
    const result = await api.applySceneTemplate(sceneTemplateId, draft);
    if (!mounted.current || epoch.current !== scope) return;
    setDraft(result.draft); setSceneId(result.draft.scenes[0]?.scene_id ?? ""); setSceneTemplateDetail(result.template); setSceneTemplateError("");
    setMessage("Templateを現在のdraftへ適用しました。保存してからGenerateしてください。");
  });
  function navigateSafely(action?: () => void) {
    if (!dirty || window.confirm("未保存の編集を破棄して移動しますか？")) action?.();
  }
  const reload = (id: string) => void perform(async () => {
    if (dirty && !window.confirm("未保存の編集を破棄して制作を開きますか？")) return;
    adopt(await api.get(id));
  });
  return <section className="h3-production" aria-label="MiniMax H3 Production">
    <header className="h3-production-header"><strong>Production</strong><div className="h3-production-actions">
      <Select aria-label="Open production" value={document?.id ?? ""} disabled={busy} onChange={e => { if (e.target.value) reload(e.target.value); }}><option value="">New production</option>{productions.map(p => <option key={p.id} value={p.id}>{p.title}</option>)}</Select>
      <Button disabled={busy} onClick={() => { if (dirty && !window.confirm("未保存の編集を破棄しますか？")) return; setDocument(undefined); setDraft(blank()); setRuntime(emptyRuntime); const url = new URL(window.location.href); url.searchParams.delete("h3Production"); window.history.replaceState(window.history.state, "", url); }} aria-label="New"><StudioIcon name="new" />New</Button>
      <Button variant="secondary" disabled={busy || locked || !dirty} onClick={() => void perform(async () => { const signature = JSON.stringify([document?.id, document?.revision, draft]); const next = await api.save(document?.id, draft, document?.revision ?? 0, keyFor(signature)); adopt(next); operationKeys.current.delete(signature); setMessage("制作計画を保存しました。"); })} aria-label="Save production"><StudioIcon name="save" />Save</Button>
      <Button disabled={busy || !document} onClick={() => void perform(async () => { if (document) adopt(await api.fork(document.id, keyFor(`fork-${document.id}`))); })} aria-label="Fork for editing"><StudioIcon name="fork" />Fork</Button>
<details className="production-toolbar-more"><summary aria-label="Production actions"><StudioIcon name="more" /></summary><div>      <Button disabled={busy} onClick={refresh}>Refresh</Button>
      <Button onClick={() => navigateSafely(onOpenGallery)}>Gallery / History</Button></div></details>
    </div><span className="production-summary"><Badge tone={ready ? "ready" : "quiet"}>{ready ? "Ready" : gate.ready ? dirty ? "未保存" : "Pinned" : "Not ready"}</Badge><span>{draft.scenes.length} scenes</span>{!gate.ready && <button type="button" className="production-readiness" title={gate.issues.map(issue => issue.message).join("\n")} onClick={() => setTab("runtime")}>Runtime確認</button>}<span>{(draft.scenes.reduce((total, item) => total + item.frame_count, 0) / 24).toFixed(1)} s</span></span></header>
    {error && <Notice tone="danger" role="alert">{error}</Notice>}{message && <Notice tone="ready">{message}</Notice>}

    {previsHandoff && <Panel aria-label="Agent previz H3 Production handoff" className="previs-h3-production-handoff">
      <h3>Agent previz → H3 Production video Reference</h3>
      <dl className="h3-production-pins">
        <div><dt>Asset / checksum</dt><dd><code>{previsHandoff.asset_id}</code><br /><code>{previsHandoff.asset_checksum}</code></dd></div>
        <div><dt>Candidate provenance</dt><dd>{previsHandoff.agent_label} · source revision {previsHandoff.source_revision} · candidate revision {previsHandoff.candidate_revision}<br />{previsHandoff.source_stage_id}</dd></div>
        <div><dt>Input video</dt><dd>{previsHandoff.duration_ms} ms ({previsHandoff.duration_basis}) · {previsHandoff.fps} fps ({previsHandoff.fps_basis}) · complete source Asset retained</dd></div>
      </dl>
      <Field label="Current Project H3 Production profile (video slot)" htmlFor="previs-h3-profile">
        <Select id="previs-h3-profile" aria-label="Previs H3 Production profile" value={previsProfileId} disabled={busy || Boolean(previsHandoffSaved)} onChange={event => {
          const next = liveVideoProductionProfiles.find(item => item.profile_id === event.target.value);
          setPrevisProfileId(next?.profile_id ?? "");
          setPrevisProfileSnapshot(next ? structuredClone(next) : undefined);
          setPrevisOutputFrameCount(undefined);
        }}>
          <option value="">Select a live video Production profile</option>
          {liveVideoProductionProfiles.map(item => <option key={item.profile_id} value={item.profile_id}>{item.title} · {item.profile_id}</option>)}
        </Select>
      </Field>
      {!liveVideoProductionProfiles.length && <Notice tone="warning">このProject scopeのlive catalogにvideo Referenceを受ける制作用Production profileがありません。別Project scopeのprofileは流用しません。</Notice>}
      {livePrevisProfile && <dl className="h3-production-pins">
        <div><dt>Selected live profile checksum</dt><dd><code>{livePrevisProfile.checksum}</code></dd></div>
        <div><dt>Generation workflow graph SHA256</dt><dd><code>{livePrevisProfile.generation_workflow_hash}</code></dd></div>
        <div><dt>Typed Reference slots</dt><dd>{livePrevisProfile.reference_slots.join(", ")}</dd></div>
        <div><dt>Output fps / frame lengths</dt><dd>{livePrevisProfile.fps} fps · {livePrevisProfile.frame_lengths.join(" / ")} frames</dd></div>
      </dl>}
      <Field label="Generated output target length (explicit)" htmlFor="previs-h3-output-frame-count" hint={`This is output Scene length from the selected live profile. Input remains the complete ${previsHandoff.duration_ms} ms clip at agent-declared ${previsHandoff.fps} fps; no input trim or max input length is inferred.`}>
        <Select id="previs-h3-output-frame-count" aria-label="H3 target output length" value={previsOutputFrameCount ?? ""} disabled={busy || Boolean(previsHandoffSaved) || !livePrevisProfile} onChange={event => setPrevisOutputFrameCount(event.target.value ? Number(event.target.value) : undefined)}>
          <option value="">Select output length explicitly</option>
          {livePrevisProfile && previsOutputFrameLengths.map(frames => <option key={frames} value={frames}>{frames} frames · {(frames / livePrevisProfile.fps).toFixed(3)} s @ {livePrevisProfile.fps} fps output</option>)}
        </Select>
      </Field>
      {previsOutputFrameCount && livePrevisProfile && <p className="studio-field-hint">Source input: {previsHandoff.duration_ms} ms at {previsHandoff.fps} fps · selected output: {Math.round(previsOutputFrameCount / livePrevisProfile.fps * 1000)} ms at {livePrevisProfile.fps} fps. The Reference Asset and checksum stay unchanged.</p>}
      <p className="studio-field-hint">Camera/action cues are stored as source-clip millisecond offsets in Reference notes and the single Scene prompt. The prompt prefix retains only the original creative brief; provenance/checksum/informational notes stay out of the model prompt.</p>
      <Button variant="secondary" disabled={busy || !livePrevisProfile || !previsOutputFrameCount || !previsProfileSnapshot || Boolean(previsHandoffSaved)} onClick={() => livePrevisProfile && previsOutputFrameCount && savePrevisHandoff(livePrevisProfile.profile_id, previsOutputFrameCount)} aria-label="Save video Reference + draft (no generation)">Save video Reference + draft (no generation)</Button>
      {previsHandoffSaved && <Notice tone={previsHandoffSaved.readiness.ready ? "ready" : "warning"}>
        Saved production {previsHandoffSaved.productionId} with Reference {previsHandoffSaved.referenceId}; live profile {previsHandoffSaved.profileId} · checksum {previsHandoffSaved.profileChecksum} · workflow {previsHandoffSaved.workflowHash}. Readiness: {previsHandoffSaved.readiness.ready ? "Ready" : "Not ready"}.
        {previsHandoffSaved.readiness.issues.map(issue => <span key={issue.code}> {issue.message}</span>)} No Generate/dispatch/assemble was called.
      </Notice>}
    </Panel>}

    <Tabs label="Production workspace" value={tab} onChange={setTab} items={[{ value: "storyboard", label: "Storyboard" }, { value: "references", label: "Reference Library", count: references.length }, { value: "review", label: "Review / Takes", count: runtime.reviews.length }, { value: "runtime", label: "Runtime / Pins" }]} />
    <div className="production-workbench">
      <aside className="production-scene-list" aria-label="Scenes"><header className="production-panel-heading"><strong>Scene List</strong><span>{draft.scenes.length}</span></header>      <div className="h3-production-scenes" aria-label="Scene timeline">{draft.scenes.map((s, index) => <button type="button" key={s.scene_id} aria-pressed={scene?.scene_id === s.scene_id} onClick={() => setSceneId(s.scene_id)}><ProductionThumbnail assetId={[...runs].reverse().find(run => run.scene_id === s.scene_id && run.status === "succeeded")?.output_asset_ids[0] ?? references.find(ref => ref.id === s.references[0]?.reference_id)?.asset_id} imageRoute={references.find(ref => ref.id === s.references[0]?.reference_id && ref.mime_type.startsWith("image/"))?.content_url} api={api} label={`Scene ${index + 1}`} /><span className="production-scene-copy"><strong><span>{String(index + 1).padStart(2, "0")}</span> {s.title}</strong><small>{(s.frame_count / 24).toFixed(2)} s · {s.references.length} refs</small></span></button>)}</div>
        <div className="h3-production-actions"><Button disabled={locked || busy || draft.scenes.length >= 128} onClick={() => { const s = newScene(draft.scenes.length + 1); setDraft({ ...draft, scenes: [...draft.scenes, s] }); setSceneId(s.scene_id); }}>Add scene</Button><Button disabled={locked || busy || !scene || draft.scenes.length >= 128} onClick={() => { if (!scene) return; const s = { ...structuredClone(scene), scene_id: newScene().scene_id, title: `${scene.title.slice(0,145)} — Copy` }; setDraft({ ...draft, scenes: [...draft.scenes.slice(0,sceneIndex+1), s, ...draft.scenes.slice(sceneIndex+1)] }); setSceneId(s.scene_id); }} aria-label="Duplicate" title="Duplicate"><StudioIcon name="reference" /></Button><Button disabled={locked || busy || sceneIndex <= 0} onClick={() => moveScene(-1)} aria-label="Move earlier" title="Move earlier"><StudioIcon name="arrow-up" /></Button><Button disabled={locked || busy || sceneIndex >= draft.scenes.length - 1} onClick={() => moveScene(1)} aria-label="Move later" title="Move later"><StudioIcon name="arrow-down" /></Button><Button variant="danger" disabled={locked || busy || !scene} onClick={() => { if (window.confirm("このSceneを計画から削除しますか？")) setDraft({ ...draft, scenes: draft.scenes.filter(s => s.scene_id !== scene?.scene_id) }); }} aria-label="Remove scene" title="Remove scene"><StudioIcon name="trash" /></Button></div></aside>
      <div className="production-current-preview"><header className="production-panel-heading"><strong>Scene {String(sceneIndex + 1).padStart(2, "0")}</strong><span>{scene?.title ?? "Sceneを追加"}</span>{sceneTakes.length > 0 && <Select aria-label="Current take" value={takeA ?? sceneOutput ?? ""} onChange={event => setTakeA(event.target.value)}>{sceneTakes.map((take,index) => <option key={take.assetId} value={take.assetId}>Take {index + 1}</option>)}</Select>}</header>{previewReference && !takeA && !sceneOutput ? <Media api={api} route={previewReference.content_url} type={previewReference.mime_type.startsWith("audio/") ? "audio" : previewReference.mime_type.startsWith("video/") ? "video" : "image"} label={`Reference preview · ${previewReference.title}`} /> : <Media api={api} route={(takeA ?? sceneOutput) ? `/api/v1/assets/${takeA ?? sceneOutput}/content` : undefined} label="Current take" />}<div className="production-take-strip" aria-label="Scene takes">{sceneTakes.map((take,index) => <button key={take.assetId} aria-label={`Preview Take ${index + 1}`} aria-pressed={(takeA ?? sceneOutput) === take.assetId} onClick={() => setTakeA(take.assetId)}><ProductionThumbnail assetId={take.assetId} api={api} label={`Take ${index + 1}`} /><span>Take {index + 1}</span></button>)}{!sceneTakes.length && <span className="production-take-empty">このSceneのTakeはまだありません。</span>}<button className="production-take-add" disabled={!ready || !scene} onClick={() => submit("generate")}><StudioIcon name="generate" /><span>Generate Take</span></button></div></div>
      <aside className="production-scene-settings" aria-label="Selected Scene settings"><header className="production-panel-heading"><strong>{tab === "storyboard" ? "Scene Settings" : tab === "references" ? "Reference Library" : tab === "runtime" ? "Runtime" : "Review / Takes"}</strong></header>{tab === "storyboard" && <Tabs label="Selected scene" value={sceneTab} onChange={setSceneTab} items={[{ value: "scene", label: "Scene" }, { value: "takes", label: "Takes" }, { value: "history", label: "History" }]} />}
{tab === "storyboard" && templatesAvailable && <Panel aria-label="H3 Scene Templates"><h3>Scene Templates <InlineHelp label="H3 Scene Templates"><p>Scene title、prompt、H3 frame数、seedだけを保存します。Runtime Profile、Scene ID、Reference、checkpoint、Runは含みません。</p><p>Applyは現在のdraftを書き換えるだけです。保存してからGenerateしてください。</p></InlineHelp></h3>
  {candidatesAvailable && <details className="production-options"><summary>配置済みテンプレートを取り込む <InlineHelp label="配置済みテンプレートを取り込む"><p>trustedな任意JSONを明示読込し、内容を確認してから既存Presetへ保存します。</p><p>fileが無い場合は候補0件です。自動importは行わず、Runtime Profile・Scene ID・Reference・Runも取り込みません。</p></InlineHelp></summary><div className="h3-production-actions"><Button disabled={templateLocked} onClick={readSceneTemplateCandidates} aria-label="Load bundled scene template candidates">配置済み候補を読み込む</Button><Button disabled={templateLocked || !sceneTemplateCandidateId || (selectedSceneTemplateCandidate?.candidate_type === "prompt_only" && !scene)} onClick={importSceneTemplateCandidate} aria-label="Import bundled scene template">配置済みテンプレートを取り込む</Button></div><Field label="配置済み候補" htmlFor="h3-scene-template-candidate"><Select id="h3-scene-template-candidate" aria-label="Bundled scene template candidate" value={sceneTemplateCandidateId} disabled={templateLocked || !sceneTemplateCandidates.length} onChange={event => setSceneTemplateCandidateId(event.target.value)}><option value="">候補を選択</option>{sceneTemplateCandidates.map(candidate => <option key={candidate.candidate_id} value={candidate.candidate_id}>{candidate.name} · {candidate.candidate_type === "prompt_only" ? "プロンプトのみ" : `${candidate.scenes.length} scenes`}</option>)}</Select></Field>{selectedSceneTemplateCandidate && <><p className="studio-field-hint">{selectedSceneTemplateCandidate.description || "Scene authoring fields only"}</p><p className="studio-field-hint">Source: {selectedSceneTemplateCandidate.origin === "h3_nsfw_lora_notes" ? "handoff prompt notes" : "structured scene templates"} · {selectedSceneTemplateCandidate.schema_version}</p>{selectedSceneTemplateCandidate.candidate_type === "prompt_only" ? <><Badge>プロンプトのみ・区間構成未指定</Badge><p>{selectedSceneTemplateCandidate.prompt}</p><p className="studio-field-hint">Import時に現在Sceneのframe数とseedを使って1Sceneへ構成します。</p></> : <ol>{selectedSceneTemplateCandidate.scenes.map((item, index) => <li key={`${selectedSceneTemplateCandidate.candidate_id}-${index}`}>{item.title} · {item.frame_count} frames · seed {item.seed}</li>)}</ol>}</>}{sceneTemplateCandidateError && <Notice tone="warning">{sceneTemplateCandidateError}<Button disabled={templateLocked} onClick={readSceneTemplateCandidates}>配置済み候補を再読込</Button></Notice>}{!sceneTemplateCandidateError && !sceneTemplateCandidates.length && <p className="studio-field-hint">明示読込した配置済み候補はありません。</p>}</details>}
  <Field label="Template" htmlFor="h3-scene-template"><Select id="h3-scene-template" aria-label="H3 Scene Template" value={sceneTemplateId} disabled={busy} onChange={event => { setSceneTemplateId(event.target.value); setSceneTemplateDetail(undefined); }}>{<option value="">Templateを選択</option>}{sceneTemplates.map(template => <option key={template.preset_id} value={template.preset_id}>{template.name} · v{template.revision}</option>)}</Select></Field>
  <div className="h3-production-actions"><Button disabled={busy || !sceneTemplateId} onClick={readSceneTemplate} aria-label="Read scene template">Read</Button><Button disabled={templateLocked || !sceneTemplateId} onClick={applySceneTemplate} aria-label="Apply scene template">Apply to draft</Button><Button disabled={busy} onClick={refreshSceneTemplates}>Refresh</Button></div>
  {sceneTemplateDetail && <details open><summary>{sceneTemplateDetail.name} · {sceneTemplateDetail.scenes.length} scenes</summary><p className="studio-field-hint">{sceneTemplateDetail.description || "Scene authoring fields only"}</p><ol>{sceneTemplateDetail.scenes.map((item, index) => <li key={`${sceneTemplateDetail.revision_id}-${index}`}>{item.title} · {item.frame_count} frames · seed {item.seed}</li>)}</ol></details>}
  <Field label="Save current scenes as" htmlFor="h3-scene-template-name"><Input id="h3-scene-template-name" value={sceneTemplateName} maxLength={160} disabled={templateLocked} onChange={event => setSceneTemplateName(event.target.value)} placeholder="e.g. Opening sequence" /></Field><Button variant="secondary" disabled={templateLocked || !sceneTemplateName.trim() || !draft.scenes.length} onClick={saveSceneTemplate} aria-label="Save scene template">Save Scene Template</Button>
  {sceneTemplateError && <Notice tone="warning">{sceneTemplateError}<Button disabled={busy} onClick={refreshSceneTemplates}>Template状態を更新</Button></Notice>}
  {!sceneTemplateError && !sceneTemplates.length && <p className="studio-field-hint">保存済みのH3 Scene Templateはありません。</p>}
</Panel>}
{tab === "storyboard" && sceneTab === "takes" && <div className="production-scene-takes">{sceneTakes.map((take,index) => <div className="production-take-row" key={take.assetId}><ProductionThumbnail assetId={take.assetId} api={api} label={`Take ${index + 1}`} /><span>Take {index + 1}</span><Button onClick={() => setTakeA(take.assetId)}>Preview A</Button><Button onClick={() => setTakeB(take.assetId)}>Compare B</Button></div>)}{!sceneTakes.length && <p>このSceneのTakeはまだありません。</p>}{takeB && <Media api={api} route={`/api/v1/assets/${takeB}/content`} label="Take B" />}</div>}
{tab === "storyboard" && sceneTab === "history" && <div className="production-scene-runs">{runs.filter(run => run.scene_id === scene?.scene_id).map(run => <article key={run.operation_key}><strong>{run.action}</strong><Badge>{run.status}</Badge><time>{new Date(run.created_at).toLocaleString()}</time><RunDetails run={run} /></article>)}<Button onClick={() => setTab("review")}>Review / Run actions</Button></div>}

{tab === "storyboard" && sceneTab === "scene" && <><Panel className="h3-production-editor">

        {scene && <>
          <Field label="Scene title" htmlFor="h3-scene-title"><Input id="h3-scene-title" value={scene.title} disabled={locked || busy} onChange={e => editScene({ title: e.target.value })} /></Field>

          <div className="h3-production-overview"><Field label="Duration" htmlFor="h3-scene-duration"><Select id="h3-scene-duration" value={scene.frame_count} disabled={locked || busy} onChange={e => editScene({ frame_count: Number(e.target.value) })}>{[...new Set([scene.frame_count, ...(profile?.frame_lengths ?? [56,124,243,362])])].sort((a,b) => a-b).map(frames => <option key={frames} value={frames}>{(frames/24).toFixed(2)} s · {frames} frames</option>)}</Select></Field><Field label="Seed" htmlFor="h3-scene-seed"><Input id="h3-scene-seed" inputMode="numeric" value={scene.seed} disabled={locked || busy} onChange={e => editScene({ seed: e.target.value })} /></Field></div>
          <h3>Scene references</h3><p className="studio-field-hint">{profile ? `Slot順: ${profile.reference_slots.join(" → ") || "Text only"}` : "Profileを選択すると利用できるReferenceの種類と順番が表示されます。"}</p>
          {scene.references.map((use,index) => {
            const reference = references.find(ref => ref.id === use.reference_id);
            const choices = reference ? refmods.filter(artifact => artifact.status === "succeeded" && artifact.profile_id === draft.profile_id && sameRefModSource(artifact, reference, use.revision)) : [];
            const selected = choices.find(artifact => artifact.refmod_id === use.refmod_id && artifact.revision === use.refmod_revision);
            return <div key={use.reference_id}><div className="h3-production-reference-use"><ProductionThumbnail assetId={reference?.asset_id} imageRoute={reference?.mime_type.startsWith("image/") ? reference.content_url : undefined} api={api} label="Scene reference" /><span>{index+1}. {reference?.title ?? "Reference unavailable"}</span><Input type="range" aria-label={`Reference ${index+1} strength`} min={0} max={1} step={0.05} disabled={locked || busy} value={use.strength} onChange={e => editScene({ references: scene.references.map((r,i) => i===index ? {...r,strength:Number(e.target.value)} : r) })} /><output>{use.strength.toFixed(2)}</output><Button disabled={locked || busy} onClick={() => editScene({ references: scene.references.filter(r => r.reference_id!==use.reference_id) })} aria-label="Remove reference" title="Remove reference"><StudioIcon name="trash" /></Button></div>
              {(reference?.mime_type.startsWith("image/") || use.refmod_id) && <Field label={`参照 ${index + 1} の形式`} htmlFor={`h3-reference-variant-${index}`}><Select id={`h3-reference-variant-${index}`} value={use.refmod_id ?? ""} disabled={locked || busy} onChange={e => {
                const artifact = choices.find(candidate => candidate.refmod_id === e.target.value);
                if (e.target.value && !artifact) return;
                editScene({ references: scene.references.map((r,i) => i === index ? { ...r, refmod_id: artifact?.refmod_id ?? null, refmod_revision: artifact?.revision ?? null } : r) });
              }}><option value="">元画像</option>{use.refmod_id && !selected && <option value={use.refmod_id} disabled>選択済みRefModを確認できません</option>}{choices.map(artifact => <option key={artifact.refmod_id} value={artifact.refmod_id}>{refmodLabel(artifact.variant)} · {artifact.refmod_id.slice(-8)}</option>)}</Select>{use.refmod_id && !selected && <span className="studio-field-hint">作成状態・元画像revision・Runtime Profileを確認してください。利用可否は生成前に再検証します。</span>}</Field>}
            </div>;
          })}
          <Button onClick={() => setTab("references")}>Choose references</Button>
        </>}
<details className="production-options"><summary>Production / Runtime Profile</summary>      <div className="h3-production-overview">
        <Field label="Production title" htmlFor="h3-production-title"><Input id="h3-production-title" value={draft.title} maxLength={160} disabled={locked || busy} onChange={e => setDraft({ ...draft, title: e.target.value })} /></Field>
        <Field label="Runtime Profile" htmlFor="h3-production-profile"><Select id="h3-production-profile" value={draft.profile_id} disabled={locked || busy} onChange={e => setDraft({ ...draft, profile_id: e.target.value })}><option value="">Select verified combination</option>{gate.profiles.map(p => <option key={p.profile_id} value={p.profile_id}>{p.title}</option>)}</Select></Field>
      </div>
</details>      </Panel></>}
    {tab === "references" && <div className="h3-production-layout"><Panel>
      <h3>Reusable Reference Library</h3><div className="h3-production-overview"><Input aria-label="Search references" placeholder="名前・Tagで検索" value={search} onChange={e=>setSearch(e.target.value)} /><Select aria-label="Reference category" value={category} onChange={e=>setCategory(e.target.value as typeof category)}><option value="all">All references</option>{categories.map(c=><option key={c} value={c}>{titleCase(c)}</option>)}</Select></div>
      <Field label="RefMod作成Profile" htmlFor="h3-refmod-profile"><Select id="h3-refmod-profile" value={refmodProfileId ?? draft.profile_id} disabled={busy} onChange={e => setRefModProfileId(e.target.value)}><option value="">Profileを選択してください</option>{gate.profiles.map(p => <option key={p.profile_id} value={p.profile_id} disabled={!p.refmod_creation}>{p.title} · {p.purpose === "validation" ? "検証用" : "制作用"}{!p.refmod_creation ? " · RefMod作成非対応" : ""}</option>)}</Select></Field>
      <p className="studio-field-hint">Fullは画像の細部を保持し、Compressedは参照を小さくまとめます。作成済みRefModは複数のSceneで再利用できます。</p>
      {!refmodProfile?.refmod_creation && <Notice>RefMod作成に対応するProfileを選択してください。</Notice>}
      {!refmodsLoaded && !refmodError && <p role="status">RefMod状態を読み込んでいます。</p>}
      {refmodError && <Notice tone="warning">{refmodError}<Button disabled={busy} onClick={refresh}>RefMod状態を更新</Button></Notice>}
      <div className="h3-production-reference-grid">{filtered.map(ref => {
        const artifacts = refmods.filter(artifact => sameRefModSource(artifact, ref));
        return <Card key={ref.id} aria-label={`Reference · ${ref.title}`}><Badge>{titleCase(ref.category)}</Badge><h4>{ref.title}</h4><p>{ref.tags.join(" · ")}</p><div className="h3-production-actions"><Button onClick={()=>setPreviewReference(ref)}>Preview</Button><Button disabled={locked || busy || !scene || scene.references.length >= 16 || scene.references.some(r=>r.reference_id===ref.id)} onClick={()=>editScene({ references:[...(scene?.references ?? []),{ reference_id:ref.id, revision:ref.revision, strength:1 }] })}>Add to scene</Button></div>
          {ref.mime_type.startsWith("image/") && <><h4>RefMod</h4>{(["full", "compressed"] as const).map(variant => {
            const variants = artifacts.filter(artifact => artifact.variant === variant);
            const profileVariants = variants.filter(artifact => artifact.profile_id === refmodProfile?.profile_id);
            const reusable = profileVariants.some(artifact => artifact.status === "succeeded");
            const unfinished = profileVariants.some(artifact => refmodInProgress(artifact) || artifact.status === "submission_uncertain");
            return <div key={variant}><div className="h3-production-actions"><strong>{refmodLabel(variant)}</strong><Button disabled={busy || !refmodsLoaded || Boolean(refmodError) || !refmodProfile?.refmod_creation || reusable || unfinished} onClick={() => createRefMod(ref, variant)}>{refmodLabel(variant)}を作成</Button>{refmodsLoaded && refmodProfile && !profileVariants.length && <Badge>選択Profileでは未作成</Badge>}</div>
              {variants.map(artifact => <div key={artifact.refmod_id} aria-label={`RefMod · ${refmodLabel(variant)} · ${artifact.profile_id}`}><span>{gate.profiles.find(p => p.profile_id === artifact.profile_id)?.title ?? artifact.profile_id}</span><Badge tone={artifact.status === "succeeded" ? "ready" : artifact.status === "failed" || artifact.status === "submission_uncertain" ? "warning" : "quiet"}>{refmodStatus[artifact.status]}</Badge>
                {artifact.status === "succeeded" && <Button disabled={locked || busy || !scene || artifact.profile_id !== draft.profile_id || (scene.references.length >= 16 && !scene.references.some(use => use.reference_id === ref.id)) || scene.references.some(use => use.refmod_id === artifact.refmod_id && use.refmod_revision === artifact.revision)} onClick={() => {
                  if (!scene || artifact.profile_id !== draft.profile_id) return;
                  const prior = scene.references.find(use => use.reference_id === ref.id);
                  const use = { reference_id: ref.id, revision: ref.revision, strength: prior?.strength ?? 1, refmod_id: artifact.refmod_id, refmod_revision: artifact.revision };
                  editScene({ references: prior ? scene.references.map(item => item.reference_id === ref.id ? use : item) : [...scene.references, use] });
                }}>{refmodLabel(variant)}をSceneで使用</Button>}
                {artifact.status === "succeeded" && artifact.profile_id !== draft.profile_id && <p className="studio-field-hint">Sceneでは同じRuntime Profileで作成したRefModを使用します。StoryboardでProfileを選択してください。</p>}
                {artifact.status === "submission_uncertain" && <><p className="studio-field-hint">受付状態を照合します。同じ作成処理を再送しません。</p><Button disabled={busy} onClick={() => void perform(async () => { receiveRefMod(await api.dispatchRefMod(artifact.refmod_id)); })}>受付を確認</Button></>}
                <RefModDetails artifact={artifact} />
              </div>)}
            </div>;
          })}</>}
        </Card>;
      })}</div>
      {!filtered.length && <p>該当するReferenceがありません。既存Assetから登録してください。</p>}
      {previewReference && <Media api={api} route={previewReference.content_url} type={previewReference.mime_type.startsWith("audio/") ? "audio" : previewReference.mime_type.startsWith("video/") ? "video" : "image"} label={previewReference.title} />}
    </Panel><Panel><h3>Register existing asset</h3><Field label="Asset" htmlFor="h3-reference-asset"><Select id="h3-reference-asset" value={assetId} onChange={e=>{ setAssetId(e.target.value); setRefTitle(assets.find(a=>a.assetId===e.target.value)?.label ?? ""); }}><option value="">Select from Assets</option>{assets.filter(a=>a.state==="ready").map(a=><option key={a.assetId} value={a.assetId}>{a.label} · {a.mediaType}</option>)}</Select></Field><Button onClick={() => navigateSafely(onOpenLibrary)}>Upload / Open Assets</Button><Field label="Reference name" htmlFor="h3-reference-title"><Input id="h3-reference-title" value={refTitle} onChange={e=>setRefTitle(e.target.value)} /></Field><Field label="Category" htmlFor="h3-reference-category"><Select id="h3-reference-category" value={refCategory} onChange={e=>setRefCategory(e.target.value as ReferenceCategory)}>{categories.map(c=><option key={c} value={c}>{titleCase(c)}</option>)}</Select></Field><Field label="Tags" htmlFor="h3-reference-tags"><Input id="h3-reference-tags" value={refTags} onChange={e=>setRefTags(e.target.value)} placeholder="衣装A, 主人公" /></Field><Field label="Notes" htmlFor="h3-reference-notes"><Textarea id="h3-reference-notes" value={refNotes} onChange={e=>setRefNotes(e.target.value)} rows={3} /></Field><Button variant="primary" disabled={busy || !assetId || !refTitle.trim()} onClick={()=>void perform(async()=>{ const input={ title:refTitle, category:refCategory, asset_id:assetId, notes:refNotes, tags:refTags.split(",").map(x=>x.trim()).filter(Boolean) }; const signature=JSON.stringify(input); await api.createReference({...input,idempotency_key:keyFor(signature)}); operationKeys.current.delete(signature); setReferences(await api.references()); setMessage("CAS Assetを参照するReferenceを保存しました。画像本体は複製していません。"); })}>Save reference</Button><p className="studio-field-hint">RefMod cacheは外部runtimeに保持します。音声はAudio referenceとして扱い、RefMod画像形式へ変換しません。</p></Panel></div>}
    {tab === "review" && <>
      {document && runtime.reviews.map(review=><ReviewCard key={review.review_id} review={review} productionId={document.id} api={api} busy={busy} editablePrompt={profile?.adapter_revision !== "context-loop/0.7"} onAction={(action,prompt,seed)=>void perform(async()=>{ const signature=JSON.stringify([document.id,review.review_id,action,prompt,seed]); await api.review(document.id,review.review_id,action,prompt,seed,keyFor(signature)); operationKeys.current.delete(signature); setRuntime(await api.runtime(document.id)); setMessage("RuntimeがReview操作を受け付けました。"); })} />)}
      {!runtime.reviews.length && <Notice>現在、判断待ちのReviewはありません。Generate後、RuntimeがSceneを保存すると表示されます。</Notice>}
      <Panel><h3>Saved checkpoints</h3><p className="studio-field-hint">これはRuntimeの現在値です。Studio側にcheckpointのコピーや独自の完了判定を保存しません。</p><div className="h3-production-actions">{runtime.checkpoints.map(c=><Badge key={c.scene} tone={c.ready ? "ready" : "warning"}>Scene {c.scene} · {c.ready ? "Ready" : "Not ready"}</Badge>)}</div></Panel>
      <Panel><h3>Run history / Take comparison</h3>{runs.map(run=><div className="h3-production-run" key={run.operation_key}><div><strong>{draft.scenes.find(s=>s.scene_id===run.scene_id)?.title ?? "Assembly"}</strong><span>{run.action} · {run.status}{run.submission_uncertain ? " · 受付未確認（自動再送しません）" : ""}</span><time>{new Date(run.created_at).toLocaleString()}</time><RunDetails run={run} /></div><div className="h3-production-actions">{(run.status==="dispatch_pending" || (run.status==="failed" && run.submission_uncertain)) && <Button disabled={busy} onClick={()=>void perform(async()=>{ if (document) setDocument(await api.dispatch(document.id,run.operation_key)); })}>{run.submission_uncertain ? "Reconcile submission" : "Resume dispatch"}</Button>}{["queued","running","claimed"].includes(run.status) && <Button variant="danger" disabled={busy} onClick={()=>void perform(async()=>{ if(document && window.confirm("このRunの停止を要求しますか？保存済みcheckpointは削除しません。")) setDocument(await api.cancel(document.id,run.operation_key)); })}>Stop run</Button>}{run.output_asset_ids.map(id=><span className="h3-production-actions" key={id}><Button onClick={()=>setTakeA(id)}>Preview A</Button><Button onClick={()=>setTakeB(id)}>Compare B</Button></span>)}</div></div>)}{!runs.length && <p>まだRunはありません。</p>}</Panel>
      {(takeA || takeB) && <div className="h3-production-compare"><Media api={api} route={takeA ? `/api/v1/assets/${takeA}/content` : undefined} label="Take A" />{takeB && <Media api={api} route={`/api/v1/assets/${takeB}/content`} label="Take B" />}</div>}
    </>}
    {tab === "runtime" && <Panel>{!gate.ready && gate.issues.map(issue => <Notice tone="warning" key={issue.code}>{issue.message}</Notice>)}<h3>Pinned execution environment</h3><p>StudioはProject・Reference・Runと成果物を管理します。Sceneの継続、Review、checkpoint、結合は外部Context Loopが実行します。</p><Button disabled={busy} onClick={refresh}>Check readiness</Button>{profile ? <><dl className="h3-production-pins">{Object.entries(profile.repositories).map(([name,sha])=><div key={name}><dt>{name}</dt><dd><code>{sha}</code></dd></div>)}<div><dt>Workflow JSON</dt><dd><code>{profile.generation_workflow_hash}</code></dd></div><div><dt>LoRA</dt><dd>{profile.lora_artifact_ids.join(", ") || "None (explicitly pinned)"}</dd></div><div><dt>Evidence</dt><dd>{profile.evidence_id}</dd></div></dl><details><summary>Model / artifact checksums</summary>{Object.entries(profile.artifacts).map(([name,sha])=><p key={name}>{name}<br/><code>{sha}</code></p>)}</details></> : <Notice tone="warning">管理者が既存Workflow Registryの実測済みworkflowとruntimeのcommit / model checksumを登録すると利用できます。設定未完了でも制作計画とReference Libraryは保存可能です。</Notice>}<details><summary>Administrator setup</summary><p>APIとworkerの両方に<code>GENERATION_STUDIO_H3_PRODUCTION_CONFIG</code>を設定します。接続先は既存のComfyUI設定を再利用し、本体やcustom nodeを自動インストール・更新しません。</p><p>実行済み計画を変更する場合はForkしてください。Resumeでは同じruntime identityと承認済みprofileを使用します。</p></details></Panel>}
    {tab === "runtime" && profile && <Panel><h3>Profileの用途</h3><p>{profile.purpose === "validation" ? "検証用：このProfileで記録した解像度・Sceneの長さ・参照条件を確認するための設定です。" : "制作用：このProfileに固定した実行条件を使用します。"}</p><dl className="h3-production-pins"><div><dt>Context Loop adapter</dt><dd>{profile.adapter_revision}</dd></div></dl></Panel>}
</aside>
      <div className="production-direction">{scene && <>          <div className="production-prompt-heading"><label htmlFor="h3-scene-prompt">Scene Prompt</label>{onOpenAssistant && <Button className="h3-assistant-action" onClick={onOpenAssistant}><StudioIcon name="assistant" />AI Assist</Button>}</div><Field label="Scene prompt" className="production-prompt-field" htmlFor="h3-scene-prompt"><Textarea id="h3-scene-prompt" value={scene.prompt} rows={3} maxLength={32000} disabled={locked || busy} onChange={e => editScene({ prompt: e.target.value })} /></Field></>}<details className="production-shared-direction"><summary>Production Direction <span>Continuity / Style / Sound</span></summary><Field label="Continuity / Sound direction" htmlFor="h3-shared-direction"><Textarea id="h3-shared-direction" rows={5} value={draft.brief} disabled={locked || busy} onChange={e => setDraft({ ...draft, brief:e.target.value })} /></Field><p>{draft.scenes.length} scenes · {(draft.scenes.reduce((total,s) => total+s.frame_count,0)/24).toFixed(1)} s raw duration</p><p className="studio-field-hint">継続部分のtrim後の尺・音声同期・結合結果はContext Loopが決定します。</p></details></div>
      <div className="h3-production-generate"><span className="production-save-status"><i />{dirty ? "未保存の変更" : "All changes saved"}</span><Button variant="primary" disabled={!ready || !scene} onClick={() => submit("generate")} aria-label="Generate selected scene"><StudioIcon name="assistant" />Generate Scene</Button><Button disabled={!ready || !locked || !scene} onClick={() => submit("resume")} aria-label="Resume selected scene"><StudioIcon name="play" />Resume</Button><Button disabled={!ready || !locked || !profile?.assembly} onClick={() => submit("assemble")} aria-label="Assemble approved scenes"><StudioIcon name="storyboard" />Assemble</Button><Button onClick={() => setTab("review")} aria-label="Open Review"><StudioIcon name="draft" />Review</Button></div>
      </div>

  </section>;
}
