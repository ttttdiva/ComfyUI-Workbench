import { useEffect, useRef, useState } from "react";
import { ConversationView, type Message } from "@studio/agent-chat";
import "@studio/agent-chat/styles.css";
import { assistantConversation } from "./conversation/assistantAdapter";
import type {
  AssistantArtifact,
  AssistantEditingApiClient,
  AssistantProposalCreateInput,
  AssistantSessionWithTurns,
} from "./api";
import { StudioApiError } from "./api/client";
import type { AssistantCapability, LLMApiClient } from "./api/llmTypes";
import { selectAutomaticAssistantCapability } from "./api/llmClient";
import type { PreviewConversationBinding } from "./conversation/previewAdapter";
import { SelectMenu, Textarea } from "./StudioPrimitives";
import "./AssistantRevisionSheet.css";

export interface AssistantRevisionSheetProps {
  client: AssistantEditingApiClient;
  capabilityClient?: LLMApiClient;
  artifactId?: string;
  media?: "image" | "video" | "h3";
  /** Optional parent-owned hint used when an image/video workspace already
   * knows its current prompt. The server artifact remains authoritative. */
  currentPrompt?: string;
  onArtifactChange?: (artifact: AssistantArtifact) => void;
  /** H3 keeps a typed content projection separate from the shared envelope;
   * fetch that canonical content before invoking the H3 Start Over CAS. */
  loadStartOverCanonicalPrompt?: () => Promise<Record<string, unknown>>;
  onOpenSettings?: () => void;
  onOpenGeneration?: () => void;
  onOpenRuns?: () => void;
  previewBinding?: PreviewConversationBinding;
}

function safeError(error: unknown, fallback: string): string {
  if (error instanceof StudioApiError) return error.message;
  return error instanceof Error && error.message ? error.message : fallback;
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function stringValue(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function canonicalLabel(canonical: unknown): string {
  const row = record(canonical);
  const fields = ["positive", "scene", "subject_action", "camera", "composition", "lighting"].map((key) => stringValue(row[key])).filter(Boolean);
  return fields.join(" · ") || "Current creative prompt";
}

function canonicalForStartOver(artifact: AssistantArtifact): Record<string, unknown> {
  const canonical = record(artifact.currentRevision.canonicalPrompt);
  const prompt = { ...canonical };
  delete prompt.media;
  return prompt;
}

function sessionHintKey(artifactId: string): string {
  return `generation-studio:assistant-session:${artifactId}`;
}

function readSessionHint(artifactId: string): string | undefined {
  try {
    const value = sessionStorage.getItem(sessionHintKey(artifactId)) ?? localStorage.getItem(sessionHintKey(artifactId));
    return value?.startsWith("ses_") ? value : undefined;
  } catch {
    return undefined;
  }
}

function writeSessionHint(artifactId: string, sessionId: string): void {
  if (!sessionId.startsWith("ses_")) return;
  try { sessionStorage.setItem(sessionHintKey(artifactId), sessionId); } catch { /* optional hint */ }
  try { localStorage.setItem(sessionHintKey(artifactId), sessionId); } catch { /* optional hint */ }
}

function assistantCapabilityReady(capability: AssistantCapability): boolean {
  if (!capability.enabled || capability.available === false) return false;
  if (capability.verification === "verified" || capability.verification === "fake") return true;
  return capability.verification === "configured"
    && capability.configured === true
    && capability.available === true
    && capability.status !== "blocked";
}

function capabilityUnavailableReason(capability: AssistantCapability): string {
  const reason = capability.reason?.trim();
  // Capability reasons are server-owned projections. Keep the dynamic reason
  // useful while refusing path/credential-looking text if an older server
  // accidentally sends an internal detail.
  if (reason && reason.length <= 240 && !/[\\/]|(?:token|secret|password|api[_-]?key|authorization|cookie)\s*[:=]/i.test(reason)) return reason;
  if (capability.status === "needs_api_key") return "Provider credential is not configured.";
  return "Unavailable";
}

function supportsAssistantMedia(capability: AssistantCapability, media: "image" | "video" | "h3" | undefined): boolean {
  if (!capability.modelId) return false;
  const capabilities = capability.models?.flatMap((model) => model.capabilities) ?? [];
  if (!media || media === "image") return capabilities.includes("image_prompt");
  if (media === "h3") return capabilities.includes("h3_base") || capabilities.includes("h3_reference");
  return capabilities.includes("video_prompt");
}

export function AssistantRevisionSheet({ client, capabilityClient, artifactId, media, currentPrompt, onArtifactChange, loadStartOverCanonicalPrompt, onOpenSettings, onOpenGeneration, onOpenRuns, previewBinding }: AssistantRevisionSheetProps) {
  const [artifact, setArtifact] = useState<AssistantArtifact>();
  const [session, setSession] = useState<AssistantSessionWithTurns>();
  const [instruction, setInstruction] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [startOverConfirm, setStartOverConfirm] = useState(false);
  const [assistantCapabilities, setAssistantCapabilities] = useState<AssistantCapability[]>([]);
  const [assistantSelectionKey, setAssistantSelectionKey] = useState("");
  const [externalEgressApproved, setExternalEgressApproved] = useState(false);
  const [pendingMessage, setPendingMessage] = useState<Message>();
  const [sending, setSending] = useState(false);
  const [retryInstruction, setRetryInstruction] = useState<string>();
  const abortRef = useRef<AbortController>();
  const attemptRef = useRef<{
    text: string;
    key: string;
    selectionKey: string;
    previewKey?: string;
    artifact?: AssistantArtifact;
    request?: AssistantProposalCreateInput;
  }>();
  const epochRef = useRef(0);
  const artifactRef = useRef<AssistantArtifact>();
  const sessionRef = useRef<AssistantSessionWithTurns>();
  artifactRef.current = artifact;
  sessionRef.current = session;
  const previewBindingRef = useRef(previewBinding);
  previewBindingRef.current = previewBinding;
  const previousPreviewKey = useRef(previewBinding?.key);

  const modelCapabilities = assistantCapabilities.filter((capability) => supportsAssistantMedia(capability, media ?? artifact?.media));
  const selectedCapability = modelCapabilities.find((capability) => `${capability.providerId}:${capability.modelId}` === assistantSelectionKey);
  const providerLabel = (providerId: string | undefined) => assistantCapabilities.find((capability) => capability.providerId === providerId && !capability.modelId)?.label ?? "Assistant provider";
  const selectedLabel = selectedCapability ? `${selectedCapability.label} · ${providerLabel(selectedCapability.providerId)}` : "Not selected";
  const hasCapabilityCatalog = Boolean(capabilityClient || client.getCapabilities);
  const selectionReady = hasCapabilityCatalog ? Boolean(selectedCapability && assistantCapabilityReady(selectedCapability)) : true;
  const egressRequired = selectedCapability?.requiresExternalEgress === true;
  const costBudgetMicros = selectedCapability?.defaultMaxCostMicros;
  const assistantModelOptions = modelCapabilities.map((capability) => {
    const available = assistantCapabilityReady(capability);
    const value = `${capability.providerId}:${capability.modelId}`;
    const label = `${capability.label} · ${providerLabel(capability.providerId)}${capability.verification === "configured" ? " · configured" : capability.verification === "fake" ? " · simulation" : ""}`;
    return {
      value,
      label,
      disabled: !available,
      description: available ? undefined : capabilityUnavailableReason(capability),
    };
  });
  useEffect(() => { setExternalEgressApproved(false); }, [artifact?.currentRevisionId, artifact?.currentRevisionChecksum, assistantSelectionKey]);

  useEffect(() => {
    let active = true;
    const loadCapabilities = capabilityClient?.getAssistantCapabilities ?? client.getCapabilities;
    if (!loadCapabilities) {
      setAssistantCapabilities([]);
      setAssistantSelectionKey("");
      return () => { active = false; };
    }
    void loadCapabilities().then((rows) => {
      if (!active) return;
      setAssistantCapabilities(rows);
      const requestedMedia = media ?? artifactRef.current?.media;
      const candidates = rows.filter((capability) => supportsAssistantMedia(capability, requestedMedia));
      const automatic = selectAutomaticAssistantCapability(candidates, assistantCapabilityReady);
      setAssistantSelectionKey((current) => {
        const currentCapability = candidates.find((capability) => `${capability.providerId}:${capability.modelId}` === current);
        if (currentCapability && assistantCapabilityReady(currentCapability)) return current;
        return automatic?.providerId && automatic.modelId ? `${automatic.providerId}:${automatic.modelId}` : "";
      });
    }).catch(() => {
      if (active) {
        setAssistantCapabilities([]);
        setAssistantSelectionKey("");
      }
    });
    return () => { active = false; };
  }, [artifactId, capabilityClient, client, media]);

  const hydrate = async (nextArtifactId: string, epoch: number) => {
    try {
      const nextArtifact = await client.getArtifact(nextArtifactId);
      if (epoch !== epochRef.current) return;
      setArtifact(nextArtifact);
      onArtifactChange?.(nextArtifact);
      setStartOverConfirm(false);
      setError(undefined);
      const hint = readSessionHint(nextArtifactId);
      if (hint || client.getLatestSession) {
        try {
          const nextSession = hint ? await client.getSession(hint, { limit: 100 }) : await client.getLatestSession?.(nextArtifactId);
          if (epoch !== epochRef.current) return;
          if (!nextSession) return;
          if (nextSession.artifactId === nextArtifactId) {
            setSession(nextSession);
            writeSessionHint(nextArtifactId, nextSession.sessionId);
            if (nextSession.assistantSelection) {
              setAssistantSelectionKey(`${nextSession.assistantSelection.providerId}:${nextSession.assistantSelection.modelId}`);
              setExternalEgressApproved(false);
            }
          } else {
            try { sessionStorage.removeItem(sessionHintKey(nextArtifactId)); } catch { /* optional hint */ }
            try { localStorage.removeItem(sessionHintKey(nextArtifactId)); } catch { /* optional hint */ }
          }
        } catch {
          // 一時的な接続失敗や古いhydrate完了で保存済み会話のhintを消さない。
          if (epoch === epochRef.current) setError("Conversation could not be loaded. Reconnect to recover the saved history.");
        }
      }
    } catch (cause: unknown) {
      if (epoch === epochRef.current) {
        setArtifact(undefined);
        setSession(undefined);
        setError(safeError(cause, "The current Assistant artifact is unavailable."));
      }
    }
  };

  useEffect(() => {
    epochRef.current += 1;
    const epoch = epochRef.current;
    setArtifact(undefined);
    setSession(undefined);
    setInstruction("");
    setExternalEgressApproved(false);
    setError(undefined);
    setNotice(undefined);
    setBusy(false); setSending(false); setPendingMessage(undefined); setRetryInstruction(undefined);
    abortRef.current?.abort(); attemptRef.current = undefined;
    if (artifactId) void hydrate(artifactId, epoch);
    return () => { epochRef.current += 1; abortRef.current?.abort(); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [artifactId, client]);

  useEffect(() => {
    const previous = previousPreviewKey.current;
    previousPreviewKey.current = previewBinding?.key;
    if (previous === undefined || previous === previewBinding?.key) return;
    epochRef.current += 1;
    abortRef.current?.abort(); attemptRef.current = undefined;
    setBusy(false); setSending(false); setPendingMessage(undefined); setRetryInstruction(undefined);
    setExternalEgressApproved(false);
    // 同じ作品の選択切替では既存会話を保持し、古い応答だけを無効化する。
    if (artifactId) void hydrate(artifactId, epochRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [previewBinding?.key]);

  const createChat = async () => {
    const current = artifactRef.current;
    if (!current || busy) return;
    attemptRef.current = undefined; setRetryInstruction(undefined);
    setExternalEgressApproved(false);
    const epoch = epochRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const next = await client.createSession({ artifactId: current.artifactId, media: media ?? current.media, idempotencyKey: `assistant-chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}` });
      if (epoch !== epochRef.current) return;
      const hydrated = await client.getSession(next.sessionId, { limit: 100 });
      if (epoch !== epochRef.current) return;
      setSession(hydrated);
      writeSessionHint(current.artifactId, hydrated.sessionId);
      setNotice("New chat started; the current prompt and references were kept.");
    } catch (cause: unknown) {
      if (epoch === epochRef.current) setError(safeError(cause, "A new Assistant chat could not be started."));
    } finally {
      if (epoch === epochRef.current) setBusy(false);
    }
  };

  const updatePrompt = async (retryText?: string) => {
    let current = artifactRef.current;
    const text = (retryText ?? instruction).trim();
    if (!current || !text || busy) return;
    const approvedForRequest = externalEgressApproved;
    // 同意を送信時に消費し、Stopによるepoch変更後も再利用させない。
    setExternalEgressApproved(false);
    const epoch = epochRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    const controller = new AbortController(); abortRef.current = controller;
    const target = previewBindingRef.current;
    const previousAttempt = attemptRef.current;
    const selectionKey = hasCapabilityCatalog ? assistantSelectionKey : "";
    // Retry は保存・送信済みの request を回収する。新しい送信は現在の controls を保存する。
    const replay = Boolean(retryText && previousAttempt?.request && previousAttempt.artifact
      && previousAttempt.text === text && previousAttempt.selectionKey === selectionKey
      && previousAttempt.previewKey === target?.key);
    const attempt: NonNullable<typeof attemptRef.current> = replay ? previousAttempt! : { text, key: `assistant-proposal-${crypto.randomUUID()}`, selectionKey, previewKey: target?.key };
    attemptRef.current = attempt;
    setSending(true); setRetryInstruction(text);
    setPendingMessage({ id: attempt.key, role: "user", text, createdAt: new Date().toISOString() });
    try {
      if (target?.blockedReason) throw new Error(target.blockedReason);
      if (replay) {
        current = attempt.artifact!;
      } else if (target) {
        current = await target.prepare(text, controller.signal);
        if (epoch !== epochRef.current || previewBindingRef.current?.key !== target.key) return;
        if (current.artifactId !== artifactId) throw new Error("会話の作品が変わりました。再読み込みしてください。");
        artifactRef.current = current;
        setArtifact(current);
        onArtifactChange?.(current);
      }
      let activeSession = sessionRef.current;
      if (!activeSession) {
        const created = await client.createSession({ artifactId: current.artifactId, media: media ?? current.media, idempotencyKey: `assistant-chat-${Date.now()}-${Math.random().toString(36).slice(2, 8)}` });
        activeSession = await client.getSession(created.sessionId, { limit: 100 });
        if (epoch !== epochRef.current) return;
        setSession(activeSession); writeSessionHint(current.artifactId, activeSession.sessionId);
      }
      if (hasCapabilityCatalog && (!selectedCapability || !assistantCapabilityReady(selectedCapability))) {
        throw new Error("Selected Prompt LLM is unavailable.");
      }
      if (egressRequired && !approvedForRequest) {
        throw new Error("External Prompt LLM access requires explicit approval for this turn.");
      }
      const request = attempt.request ?? {
        sessionId: activeSession.sessionId,
        instruction: text,
        baseRevisionId: current.currentRevisionId,
        baseRevisionChecksum: current.currentRevisionChecksum,
        idempotencyKey: attempt.key,
        providerId: selectedCapability?.providerId,
        modelId: selectedCapability?.modelId,
        externalEgressApproved: egressRequired ? approvedForRequest : false,
        maxCostMicros: egressRequired && approvedForRequest ? costBudgetMicros : undefined,
        instructionProfile: window.sessionStorage.getItem("gs.instructionProfile") === "nsfw" ? "nsfw" : "general",
      };
      attempt.artifact = structuredClone(current);
      attempt.request = structuredClone(request);
      const nextProposal = await client.createProposal(attempt.request, { signal: controller.signal });
      if (epoch !== epochRef.current || (target && previewBindingRef.current?.key !== target.key) || artifactRef.current?.currentRevisionId !== current.currentRevisionId || artifactRef.current?.currentRevisionChecksum !== current.currentRevisionChecksum) {
        if (epoch === epochRef.current) {
          const message = "The current prompt changed while the update was preparing; reload and try again.";
          setError(message);
          void hydrate(current.artifactId, epoch).finally(() => {
            if (epoch === epochRef.current) setError(message);
          });
        }
        return;
      }
      setSending(false); // Apply開始後は停止できたと誤表示しない。
      await client.applyProposal(nextProposal.proposalId, { expectedBaseRevisionId: current.currentRevisionId, expectedBaseRevisionChecksum: current.currentRevisionChecksum, idempotencyKey: `assistant-apply-${nextProposal.proposalId}` });
      if (epoch !== epochRef.current) return;
      const refreshed = await client.getArtifact(current.artifactId);
      if (epoch !== epochRef.current) return;
      setArtifact(refreshed);
      onArtifactChange?.(refreshed);
      setInstruction("");
      setRetryInstruction(undefined); attemptRef.current = undefined;
      setExternalEgressApproved(false);
      setStartOverConfirm(false);
      const nextSession = await client.getSession(request.sessionId, { limit: 100 });
      if (epoch === epochRef.current) setSession(nextSession);
      setNotice("Prompt updated. Generate remains a separate action.");
    } catch (cause: unknown) {
      if (epoch === epochRef.current && !controller.signal.aborted) {
        const message = safeError(cause, "The Assistant update could not be completed; reload the current prompt and try again.");
        setError(message);
        void hydrate(current.artifactId, epoch).finally(() => {
          if (epoch === epochRef.current) setError(message);
        });
      }
    } finally {
      if (epoch === epochRef.current) setBusy(false);
      if (epoch === epochRef.current) { setSending(false); setPendingMessage(undefined); }
    }
  };

  const startOver = async () => {
    const current = artifactRef.current;
    if (!current || busy) return;
    if (!startOverConfirm) { setStartOverConfirm(true); return; }
    const epoch = epochRef.current;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      const canonicalPrompt = loadStartOverCanonicalPrompt ? await loadStartOverCanonicalPrompt() : canonicalForStartOver(current);
      if (epoch !== epochRef.current) return;
      const next = await client.startOver(current.artifactId, { canonicalPrompt, expectedRevisionId: current.currentRevisionId, expectedRevisionChecksum: current.currentRevisionChecksum, idempotencyKey: `assistant-start-over-${Date.now()}-${Math.random().toString(36).slice(2, 8)}` });
      if (epoch !== epochRef.current) return;
      setArtifact(next); onArtifactChange?.(next); setInstruction(""); setStartOverConfirm(false); setNotice("Started a new baseline; previous revisions remain in history.");
    } catch (cause: unknown) {
      if (epoch === epochRef.current) setError(safeError(cause, "Start Over could not create a new baseline."));
    } finally {
      if (epoch === epochRef.current) setBusy(false);
    }
  };

  if (!artifactId) {
    return <div className="app-sheet-content assistant-sheet-content" data-testid="assistant-revision-sheet"><p className="eyebrow">ASSISTANT</p><h2>Open a creative prompt to edit.</h2><p>Assistant updates are attached to the current image, video, or H3 artifact. Updating the prompt creates an immutable revision; Generate remains separate.</p>{onOpenSettings && <button type="button" className="secondary-button" onClick={onOpenSettings}>Open Settings</button>}</div>;
  }
  if (!artifact) {
    return <div className="app-sheet-content assistant-sheet-content" data-testid="assistant-revision-sheet"><p className="eyebrow">ASSISTANT</p><h2>Loading current revision…</h2>{error && <p className="assistant-notice" role="alert">{error}</p>}</div>;
  }
  const mediaLabel = artifact.media === "h3" ? "H3" : artifact.media === "video" ? "Video" : "Image";
  return <div className="app-sheet-content assistant-sheet-content" data-testid="assistant-revision-sheet">
    <p className="eyebrow">CONTEXTUAL ASSISTANT / {mediaLabel.toUpperCase()}</p>
    <h2>Create with Assistant.</h2>
    <p>Keep your work in view and describe the next change. Your conversation follows this work; generate when ready.</p>
    {previewBinding && <p className="assistant-notice" role="status">会話の対象: {previewBinding.label}{previewBinding.blockedReason ? ` · ${previewBinding.blockedReason}` : " · 画像・設定の参照を固定して編集します"}</p>}
    <ConversationView messages={[...(session ? assistantConversation(session, artifact).messages : []), ...(pendingMessage ? [pendingMessage] : [])]} pending={sending ? "Assistant is preparing your edit…" : undefined} />
    <details className="assistant-context-details"><summary>編集コンテキスト · {session ? "継続会話" : "新しい会話"} · 参照 {artifact.references.length}</summary><dl className="assistant-context-list"><dt>Current revision</dt><dd>Revision {artifact.currentRevision.revision} · {canonicalLabel(artifact.currentRevision.canonicalPrompt)}</dd><dt>Current session</dt><dd>{session ? "Active chat" : "No chat selected"}</dd><dt>Prompt LLM</dt><dd>{selectedLabel}</dd><dt>References</dt><dd>{artifact.references.length ? `${artifact.references.length} pinned reference${artifact.references.length === 1 ? "" : "s"}` : "None pinned"}</dd></dl></details>
    {hasCapabilityCatalog && <label className="field-label">Prompt LLM<SelectMenu id="assistant-prompt-llm-selector" ariaLabel="Assistant Prompt LLM" value={assistantSelectionKey} onValueChange={(value) => { setAssistantSelectionKey(value); setExternalEgressApproved(false); attemptRef.current = undefined; setRetryInstruction(undefined); }} options={assistantModelOptions} placeholder="Select a Prompt LLM" contentClassName="assistant-prompt-llm-menu" /></label>}
    {egressRequired && <label className="assistant-egress-consent"><input type="checkbox" checked={externalEgressApproved} onChange={(event) => setExternalEgressApproved(event.target.checked)} disabled={busy} />Allow this Assistant turn to use the configured remote Prompt LLM{costBudgetMicros ? ` · max $${(costBudgetMicros / 1_000_000).toFixed(2)}` : ""}</label>}
    <div className="assistant-sheet-actions"><button type="button" className="secondary-button" onClick={() => void createChat()} disabled={busy}>{session ? "New Chat" : "Start Chat"}</button><button type="button" className="text-button" onClick={() => { setStartOverConfirm(false); setInstruction(""); setNotice("Draft cleared; current revision kept."); }} disabled={busy}>Clear instruction</button></div>
    <label className="field-label" htmlFor="assistant-revision-instruction">Instruction</label>
    <Textarea id="assistant-revision-instruction" aria-label="Assistant instruction" value={instruction} onChange={(event) => { setInstruction(event.target.value); setExternalEgressApproved(false); attemptRef.current = undefined; setRetryInstruction(undefined); }} rows={4} maxLength={16_000} placeholder={currentPrompt ? "e.g. Keep the current prompt, but make the lighting warmer." : "Describe only what should change…"} disabled={busy} />
    <div className="assistant-sheet-actions"><button type="button" className="primary-button" aria-label="Update prompt" onClick={() => void updatePrompt()} disabled={busy || !instruction.trim() || !selectionReady || (egressRequired && !externalEgressApproved)}>{sending ? "Preparing edit…" : "Update prompt"}</button>
      {sending && <button type="button" className="secondary-button" onClick={() => { epochRef.current += 1; abortRef.current?.abort(); setExternalEgressApproved(false); setSending(false); setBusy(false); setPendingMessage(undefined); setNotice("Stopped waiting. No edit is applied by this response. Reconnect to check saved conversation."); }}>Stop</button>}
      {!busy && error && retryInstruction && <button type="button" className="secondary-button" disabled={!selectionReady || (egressRequired && !externalEgressApproved)} onClick={() => void updatePrompt(retryInstruction)}>Retry instruction</button>}
      <button type="button" className="text-button" disabled={busy} onClick={() => void hydrate(artifact.artifactId, epochRef.current)}>Reconnect</button>
      {onOpenGeneration && <button type="button" className="secondary-button" disabled={busy} onClick={onOpenGeneration}>Review and generate</button>}
      {previewBinding && <button type="button" className="primary-button" disabled={busy || !previewBinding.generateReady} onClick={() => { const target = previewBindingRef.current; const revision = artifactRef.current; if (!target || !revision) return; const epoch = epochRef.current; setBusy(true); setError(undefined); void Promise.resolve().then(() => target.generate(revision)).catch((cause: unknown) => { if (epoch === epochRef.current) setError(safeError(cause, "生成を開始できませんでした。")); }).finally(() => { if (epoch === epochRef.current) setBusy(false); }); }}>現在の設定で生成</button>}
      {onOpenRuns && <button type="button" className="text-button" onClick={onOpenRuns}>Runs and results</button>}
    </div>
    {previewBinding?.editRegion && <button type="button" className="secondary-button" disabled={busy} onClick={() => previewBindingRef.current?.editRegion?.()}>編集範囲を指定</button>}
    <section className="assistant-sheet-actions"><button type="button" className="secondary-button" onClick={() => void startOver()} disabled={busy}>{startOverConfirm ? "Confirm Start Over" : "Start Over"}</button>{startOverConfirm && <button type="button" className="text-button" onClick={() => setStartOverConfirm(false)} disabled={busy}>Cancel</button>}</section>
    {startOverConfirm && <p className="assistant-notice" role="alert">Start Over creates a new baseline and keeps previous revisions in history. Confirm to continue.</p>}
    {error && <p className="assistant-notice" role="alert">{error}</p>}{error && retryInstruction && <p className="assistant-notice">Retry は前の送信を回収します。現在の設定を反映する場合は Update prompt で新しく送信してください。生成の課金同意は再承認が必要です。</p>}
    {notice && <p className="assistant-notice" role="status">{notice}</p>}
  </div>;
}

export default AssistantRevisionSheet;
