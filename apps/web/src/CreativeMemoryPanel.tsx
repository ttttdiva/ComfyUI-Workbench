import { useCallback, useEffect, useRef, useState } from "react";
import { Badge, Button, Card, Checkbox, Input, Notice, Panel, Select, Textarea } from "./StudioPrimitives";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type {
  CreativeMemoryApiClient,
  CreativeMemoryCandidate,
  CreativeMemoryFeedbackEvent,
  CreativeMemoryGoal,
  CreativeMemoryLesson,
  CreativeMemoryRetrieval,
} from "./api/creativeMemoryTypes";
import "./CreativeMemoryPanel.css";

export interface CreativeMemorySharedProps {
  apiClient: CreativeMemoryApiClient;
  goals: CreativeMemoryGoal[];
  currentGoalId?: string;
  onGoalsChange: (goals: CreativeMemoryGoal[]) => void;
  onCurrentGoalChange: (goalId?: string) => void;
}

function canonicalFacets(goal?: CreativeMemoryGoal): string[] {
  return goal?.facets.map((facet) => facet.canonical ?? facet.label).filter(Boolean) ?? [];
}

function readableDate(value: string | undefined): string {
  if (!value) return "Not recorded";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function memoryContext(goal: CreativeMemoryGoal, query?: string) {
  return {
    goal_id: goal.goal_id,
    query: query?.trim() || goal.description || goal.title,
    facets: canonicalFacets(goal),
    modality: goal.modality,
  };
}

function evidenceLabel(item: CreativeMemoryRetrieval["positive"][number]): string {
  return item.intervention?.exact_text || item.intervention?.semantic_concept || "Facet-only Evidence";
}

function EvidenceCard({ item, tone, onInspect, onOpenSource }: {
  item: CreativeMemoryRetrieval["positive"][number];
  tone: "ready" | "danger" | "warning";
  onInspect?: (interventionId: string) => void;
  onOpenSource?: (runId?: string | null) => void;
}) {
  return <Card className="creative-memory-evidence-card">
    <div className="creative-memory-card-row">
      <div><p className="eyebrow">{item.facet}</p><strong>{evidenceLabel(item)}</strong></div>
      <Badge tone={tone}>{item.verdict}</Badge>
    </div>
    <p className="creative-memory-meta">{item.evaluator_type ?? "evidence"} · {item.quality} · confidence {Math.round((item.confidence ?? 0) * 100)}%</p>
    {item.context_mismatch.length > 0 && <p className="form-hint">Context differs: {item.context_mismatch.join(", ")}</p>}
    <div className="creative-memory-source-row">
      <span>Attempt {item.source_attempt_id ? "linked" : "not linked"}</span>
      <span>Run {item.source_run_id ? "available" : "not linked"}</span>
      <span>Output {item.source_output_version_id ? "available" : "not linked"}</span>
      {item.source_run_id && onOpenSource && <Button variant="quiet" onClick={() => onOpenSource(item.source_run_id)}>Open source History</Button>}{onInspect && item.intervention_id && <Button variant="quiet" onClick={() => onInspect(item.intervention_id!)}>Evidence detail</Button>}
    </div>
  </Card>;
}

function GoalSummary({ goal }: { goal: CreativeMemoryGoal }) {
  return <div className="creative-memory-goal-summary">
    <div><p className="eyebrow">CURRENT GOAL</p><h3>{goal.title}</h3><p>{goal.description}</p></div>
    <Badge tone={goal.status === "active" ? "ready" : goal.status === "rejected" ? "warning" : "quiet"}>{goal.status}</Badge>
    <div className="creative-memory-facets" aria-label="Goal facets">
      {goal.facets.map((facet) => <span key={`${facet.goal_facet_id ?? facet.canonical}:${facet.label}`} className="creative-memory-facet"><strong>{facet.label}</strong><small>{facet.canonical ?? facet.label}</small></span>)}
    </div>
  </div>;
}

export function CreativeMemoryWorkspace({ apiClient, goals, currentGoalId, onGoalsChange, onCurrentGoalChange, onOpenHistory }: CreativeMemorySharedProps & { onOpenHistory?: (runId?: string | null) => void }) {
  const currentGoal = goals.find((goal) => goal.goal_id === currentGoalId) ?? goals[0];
  const [brief, setBrief] = useState("");
  const [structured, setStructured] = useState<Awaited<ReturnType<CreativeMemoryApiClient["extractGoal"]>>>();
  const [retrieval, setRetrieval] = useState<CreativeMemoryRetrieval>();
  const [lessons, setLessons] = useState<CreativeMemoryLesson[]>([]);
  const [feedback, setFeedback] = useState<CreativeMemoryFeedbackEvent[]>([]);
  const [correctionId, setCorrectionId] = useState<string>();
  const [correctionText, setCorrectionText] = useState("");
  const [busy, setBusy] = useState<string>();
  const [notice, setNotice] = useState<{ tone: "info" | "warning" | "ready"; message: string }>();
  const [memoryDetail, setMemoryDetail] = useState<Record<string, unknown>>();
  const [lessonEdits, setLessonEdits] = useState<Record<string, string>>({});
  const [lessonSelection, setLessonSelection] = useState<string[]>([]);
  const [mergeStatement, setMergeStatement] = useState("");
  const [splitLessonId, setSplitLessonId] = useState<string>();
  const [splitStatements, setSplitStatements] = useState<[string, string]>(["", ""]);
  const [lessonScopeEdits, setLessonScopeEdits] = useState<Record<string, string>>({});
  const [lessonScopeRefEdits, setLessonScopeRefEdits] = useState<Record<string, string>>({});
  const [goalDraft, setGoalDraft] = useState<{ title: string; description: string; modality: CreativeMemoryGoal["modality"]; facets: CreativeMemoryGoal["facets"] }>();
  const [lessonSuggestion, setLessonSuggestion] = useState<Awaited<ReturnType<CreativeMemoryApiClient["suggestLesson"]>>>();

  const refresh = useCallback(async (goal?: CreativeMemoryGoal) => {
    const selected = goal ?? currentGoal;
    setBusy("refresh");
    try {
      const [lessonRows, feedbackRows, retrieved] = await Promise.all([
        apiClient.listLessons(),
        apiClient.listFeedback(selected?.goal_id),
        selected ? apiClient.retrieve(memoryContext(selected)) : Promise.resolve(undefined),
      ]);
      setLessons(lessonRows);
      setFeedback(feedbackRows);
      setRetrieval(retrieved);
      setLessonEdits(Object.fromEntries(lessonRows.map((lesson) => [lesson.lesson_id, lesson.statement])));
      setLessonScopeEdits(Object.fromEntries(lessonRows.map((lesson) => [lesson.lesson_id, lesson.memory_scope?.kind ?? "general"])));
      setLessonScopeRefEdits(Object.fromEntries(lessonRows.map((lesson) => [lesson.lesson_id, lesson.memory_scope?.ref_id ?? ""])));
      setNotice(undefined);
    } catch (error) {
      setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Creative Memory could not be loaded." });
    } finally { setBusy(undefined); }
  }, [apiClient, currentGoal]);

  useEffect(() => { void refresh(currentGoal); }, [currentGoal?.goal_id]); // eslint-disable-line react-hooks/exhaustive-deps

  const structureGoal = async () => {
    if (!brief.trim()) return;
    setBusy("structure"); setNotice(undefined);
    try { setStructured(await apiClient.extractGoal(brief.trim())); }
    catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Goal could not be structured." }); }
    finally { setBusy(undefined); }
  };
  const saveStructuredGoal = async () => {
    if (!structured) return;
    setBusy("save-goal"); setNotice(undefined);
    try {
      const saved = await apiClient.createGoal({ title: structured.title, description: structured.description, modality: structured.modality as CreativeMemoryGoal["modality"], facets: structured.facets, status: "active" });
      const next = [saved, ...goals.filter((row) => row.goal_id !== saved.goal_id)];
      onGoalsChange(next); onCurrentGoalChange(saved.goal_id); setBrief(""); setStructured(undefined);
      setNotice({ tone: "ready", message: `Goal saved. ${saved.facets.length} facets are ready for Evidence.` });
      await refresh(saved);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Goal could not be saved." }); }
    finally { setBusy(undefined); }
  };
  const updateGoalStatus = async (status: CreativeMemoryGoal["status"]) => {
    if (!currentGoal) return;
    setBusy("goal-status");
    try {
      const saved = await apiClient.updateGoal(currentGoal.goal_id, { title: currentGoal.title, description: currentGoal.description, modality: currentGoal.modality, facets: currentGoal.facets, status });
      onGoalsChange(goals.map((row) => row.goal_id === saved.goal_id ? saved : row));
      setNotice({ tone: "ready", message: "Goal marked " + status + ". Facet Evidence remains available for cross-goal reuse." });
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Goal status could not be updated." }); }
    finally { setBusy(undefined); }
  };
  const beginGoalEdit = () => {
    if (!currentGoal) return;
    setGoalDraft({
      title: currentGoal.title,
      description: currentGoal.description,
      modality: currentGoal.modality,
      facets: currentGoal.facets.map((facet) => ({ ...facet, synonyms: [...(facet.synonyms ?? [])], related: [...(facet.related ?? [])] })),
    });
  };
  const saveGoalEdit = async () => {
    if (!currentGoal || !goalDraft || !goalDraft.title.trim()) return;
    const facets = goalDraft.facets
      .map((facet) => ({ ...facet, label: facet.label.trim(), canonical: facet.canonical?.trim() || undefined, description: facet.description?.trim() || "" }))
      .filter((facet) => facet.label);
    setBusy("goal-edit");
    try {
      const saved = await apiClient.updateGoal(currentGoal.goal_id, {
        title: goalDraft.title.trim(),
        description: goalDraft.description.trim(),
        modality: goalDraft.modality,
        facets,
        status: currentGoal.status,
      });
      onGoalsChange(goals.map((row) => row.goal_id === saved.goal_id ? saved : row));
      setGoalDraft(undefined);
      setNotice({ tone: "ready", message: "Goal and facets updated. Existing Evidence keeps its original provenance and cross-goal concepts." });
      await refresh(saved);
    } catch (error) {
      setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Goal could not be updated." });
    } finally { setBusy(undefined); }
  };
  const draftLessonSuggestion = async () => {
    if (!currentGoal) return;
    setBusy("lesson-suggest");
    try {
      const suggestion = await apiClient.suggestLesson(memoryContext(currentGoal));
      setLessonSuggestion(suggestion);
      setNotice({
        tone: suggestion.supporting_evidence_ids.length || suggestion.contradictory_evidence_ids.length ? "info" : "warning",
        message: suggestion.source === "llm"
          ? "Assistant drafted a Lesson candidate from selected Evidence. Review it before saving."
          : "Provider unavailable or invalid output; a deterministic Evidence-based Lesson candidate was drafted instead.",
      });
    } catch (error) {
      setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lesson candidate could not be drafted." });
    } finally { setBusy(undefined); }
  };
  const saveLessonSuggestion = async () => {
    if (!lessonSuggestion || !lessonSuggestion.statement.trim()) return;
    const evidenceCount = lessonSuggestion.supporting_evidence_ids.length + lessonSuggestion.contradictory_evidence_ids.length;
    if (!evidenceCount) {
      setNotice({ tone: "warning", message: "A derived Lesson needs at least one Evidence reference before it can be saved." });
      return;
    }
    setBusy("lesson-suggest-save");
    try {
      await apiClient.createLesson({
        statement: lessonSuggestion.statement.trim(),
        facet_canonicals: lessonSuggestion.facet_canonicals,
        supporting_evidence_ids: lessonSuggestion.supporting_evidence_ids,
        contradictory_evidence_ids: lessonSuggestion.contradictory_evidence_ids,
        applicable_context: lessonSuggestion.applicable_context,
        memory_scope: { kind: "general" },
        provenance: {
          operation: "assistant_suggestion",
          source: lessonSuggestion.source,
          provider_id: lessonSuggestion.provider_id,
          model_id: lessonSuggestion.model_id,
          revision_id: lessonSuggestion.revision_id,
        },
      });
      setLessonSuggestion(undefined);
      setNotice({ tone: "ready", message: "Reviewed Lesson saved with Evidence and Assistant lineage." });
      await refresh(currentGoal);
    } catch (error) {
      setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lesson could not be saved." });
    } finally { setBusy(undefined); }
  };
  const patchLesson = async (lesson: CreativeMemoryLesson, patch: Record<string, unknown>) => {
    setBusy(`lesson:${lesson.lesson_id}`);
    try {
      const saved = await apiClient.updateLesson(lesson.lesson_id, patch);
      setLessons((rows) => rows.map((row) => row.lesson_id === saved.lesson_id ? saved : row));
      setLessonEdits((rows) => ({ ...rows, [saved.lesson_id]: saved.statement }));
      setNotice({ tone: "ready", message: "Derived Lesson updated. Retrieval will use the new state." });
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lesson could not be updated." }); }
    finally { setBusy(undefined); }
  };
  const mergeSelectedLessons = async () => {
    if (lessonSelection.length < 2 || !mergeStatement.trim()) return;
    setBusy("lesson-merge");
    try {
      await apiClient.mergeLessons({ lesson_ids: lessonSelection, statement: mergeStatement.trim(), deprecate_sources: false });
      setLessonSelection([]); setMergeStatement("");
      setNotice({ tone: "ready", message: "Lessons merged into a new derived Lesson. Source Lessons were preserved." });
      await refresh(currentGoal);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lessons could not be merged." }); }
    finally { setBusy(undefined); }
  };
  const splitSelectedLesson = async () => {
    if (!splitLessonId || splitStatements.some((value) => !value.trim())) return;
    setBusy("lesson-split");
    try {
      await apiClient.splitLesson(splitLessonId, { parts: splitStatements.map((statement) => ({ statement: statement.trim() })), deprecate_source: false });
      setSplitLessonId(undefined); setSplitStatements(["", ""]);
      setNotice({ tone: "ready", message: "Lesson split into two derived Lessons. The source Lesson was preserved." });
      await refresh(currentGoal);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lesson could not be split." }); }
    finally { setBusy(undefined); }
  };
  const deleteLesson = async (lesson: CreativeMemoryLesson) => {
    setBusy(`lesson:${lesson.lesson_id}`);
    try {
      await apiClient.deleteLesson(lesson.lesson_id);
      setNotice({ tone: "ready", message: "Lesson removed from reuse. Evidence and provenance were preserved." });
      await refresh(currentGoal);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Lesson could not be removed." }); }
    finally { setBusy(undefined); }
  };
  const saveLessonScope = async (lesson: CreativeMemoryLesson) => {
    const kind = lessonScopeEdits[lesson.lesson_id] ?? "general";
    const ref = (lessonScopeRefEdits[lesson.lesson_id] ?? "").trim();
    if (kind !== "general" && !ref) { setNotice({ tone: "warning", message: "A non-general scope requires a scope reference." }); return; }
    await patchLesson(lesson, { memory_scope: { kind, ...(kind === "general" ? {} : { ref_id: ref }) } });
  };

  const correctFeedback = async () => {
    if (!currentGoal || !correctionId || !correctionText.trim()) return;
    const previous = feedback.find((row) => row.feedback_id === correctionId);
    if (!previous) return;
    setBusy("correction");
    try {
      const parsed = await apiClient.parseFeedback(correctionText.trim(), currentGoal.facets);
      await apiClient.correctFeedback(correctionId, {
        goal_id: currentGoal.goal_id,
        attempt_id: previous.attempt_id ?? undefined,
        raw_text: correctionText.trim(),
        evaluator_type: "human_explicit",
        claims: parsed.claims,
        parser_provider: parsed.provider_id,
        parser_model: parsed.model_id,
        parser_revision: parsed.revision_id,
        parser_confidence: parsed.confidence,
        evidence_quality: "observational",
      });
      setCorrectionId(undefined); setCorrectionText("");
      setNotice({ tone: "ready", message: "Feedback corrected. Superseded Evidence and dependent Lessons were invalidated." });
      await refresh(currentGoal);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Feedback correction failed." }); }
    finally { setBusy(undefined); }
  };
  const inspectIntervention = async (interventionId: string) => {
    try { setMemoryDetail(await apiClient.interventionMemory(interventionId)); }
    catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Evidence detail could not be loaded." }); }
  };
  const patchIntervention = async (patch: { deprecated?: boolean; do_not_use?: boolean }) => {
    const intervention = memoryDetail?.intervention as { intervention_id?: string } | undefined;
    if (!intervention?.intervention_id) return;
    try {
      await apiClient.updateIntervention(intervention.intervention_id, patch);
      setMemoryDetail(await apiClient.interventionMemory(intervention.intervention_id));
      setNotice({ tone: "ready", message: "Intervention reuse state updated. Raw Evidence remains available for audit." });
      await refresh(currentGoal);
    } catch (error) {
      setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Intervention could not be updated." });
    }
  };
  const patchAttribution = async (attributionId: string, patch: { direction?: "positive" | "negative" | "mixed" | "neutral"; confidence?: number; status?: "hypothesis" | "confirmed" | "rejected" | "deprecated" }) => {
    try {
      await apiClient.updateAttribution(attributionId, patch);
      const intervention = memoryDetail?.intervention as { intervention_id?: string } | undefined;
      if (intervention?.intervention_id) setMemoryDetail(await apiClient.interventionMemory(intervention.intervention_id));
      setNotice({ tone: "ready", message: "Attribution hypothesis updated. Dependent derived Lessons were marked stale for recomputation." });
      await refresh(currentGoal);
    } catch (error) { setNotice({ tone: "warning", message: error instanceof Error ? error.message : "Attribution could not be updated." }); }
  };

  return <section className="creative-memory-workspace" data-creative-memory-workspace>
    <div className="section-heading creative-memory-heading"><div><p className="eyebrow">CREATIVE MEMORY</p><h2>Generation Experience Memory</h2><p className="heading-copy">Human feedback stays authoritative. LLM structure, attribution hypotheses, and Lessons remain traceable derived knowledge.</p></div><Button variant="secondary" onClick={() => void refresh()} loading={busy === "refresh"}>Refresh</Button></div>
    {notice && <Notice tone={notice.tone === "warning" ? "warning" : notice.tone === "ready" ? "ready" : "info"}>{notice.message}</Notice>}
    <div className="creative-memory-layout">
      <Panel className="creative-memory-goals">
        <label className="field-label">Current Goal<Select aria-label="Current Creative Memory Goal" value={currentGoal?.goal_id ?? ""} onChange={(event) => onCurrentGoalChange(event.target.value || undefined)}><option value="">No goal selected</option>{goals.map((goal) => <option key={goal.goal_id} value={goal.goal_id}>{goal.title}</option>)}</Select></label>
        {currentGoal && <><GoalSummary goal={currentGoal} /><div className="creative-memory-actions"><Button variant="secondary" onClick={beginGoalEdit}>Edit Goal / Facets</Button><Button variant="secondary" onClick={() => void updateGoalStatus("accepted")}>Accept goal</Button><Button variant="secondary" onClick={() => void updateGoalStatus("rejected")}>Reject goal</Button><Button variant="quiet" onClick={() => void updateGoalStatus("archived")}>Archive</Button></div></>}
        {currentGoal && goalDraft && <Card className="creative-memory-goal-editor" aria-label="Edit Creative Memory Goal"><label>Goal title<Input aria-label="Goal title" value={goalDraft.title} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, title: event.target.value } : draft)} /></label><label>Description<Textarea aria-label="Goal description" rows={3} value={goalDraft.description} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, description: event.target.value } : draft)} /></label><label>Modality<Select aria-label="Goal modality" value={goalDraft.modality} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, modality: event.target.value as CreativeMemoryGoal["modality"] } : draft)}><option value="image">Image</option><option value="video">Video</option><option value="mixed">Mixed</option></Select></label><div className="creative-memory-goal-facet-editor"><div className="creative-memory-card-row"><strong>Facets</strong><Button variant="quiet" onClick={() => setGoalDraft((draft) => draft ? { ...draft, facets: [...draft.facets, { label: "", canonical: "", description: "" }] } : draft)}>Add facet</Button></div>{goalDraft.facets.map((facet, index) => <Card key={String(index) + ":" + (facet.goal_facet_id ?? "new")} className="creative-memory-goal-facet-row"><label>Label<Input aria-label={"Goal facet " + (index + 1) + " label"} value={facet.label} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, facets: draft.facets.map((item, itemIndex) => itemIndex === index ? { ...item, label: event.target.value } : item) } : draft)} /></label><label>Canonical concept<Input aria-label={"Goal facet " + (index + 1) + " canonical"} value={facet.canonical ?? ""} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, facets: draft.facets.map((item, itemIndex) => itemIndex === index ? { ...item, canonical: event.target.value } : item) } : draft)} /></label><label>Description<Input aria-label={"Goal facet " + (index + 1) + " description"} value={facet.description ?? ""} onChange={(event) => setGoalDraft((draft) => draft ? { ...draft, facets: draft.facets.map((item, itemIndex) => itemIndex === index ? { ...item, description: event.target.value } : item) } : draft)} /></label><Button variant="quiet" onClick={() => setGoalDraft((draft) => draft ? { ...draft, facets: draft.facets.filter((_, itemIndex) => itemIndex !== index) } : draft)}>Remove facet</Button></Card>)}</div><div className="creative-memory-actions"><Button variant="primary" onClick={() => void saveGoalEdit()} loading={busy === "goal-edit"} disabled={!goalDraft.title.trim()}>Save Goal / Facets</Button><Button variant="quiet" onClick={() => setGoalDraft(undefined)}>Cancel</Button></div></Card>}
        <Card className="creative-memory-new-goal"><p className="eyebrow">NEW GOAL</p><Textarea aria-label="Creative goal brief" rows={5} value={brief} onChange={(event) => setBrief(event.target.value)} placeholder="Describe what you want to make in normal language…" /><Button variant="secondary" onClick={() => void structureGoal()} disabled={!brief.trim()} loading={busy === "structure"}>Structure Goal + Facets</Button>{structured && <div className="creative-memory-structured"><h4>{structured.title}</h4><p>{structured.description}</p><div className="creative-memory-facets">{structured.facets.map((facet) => <span className="creative-memory-facet" key={`${facet.canonical}:${facet.label}`}><strong>{facet.label}</strong><small>{facet.canonical}</small></span>)}</div><p className="form-hint">Structured by {structured.source}. You can save this as editable Creative Memory.</p><Button variant="primary" onClick={() => void saveStructuredGoal()} loading={busy === "save-goal"}>Save Goal</Button></div>}</Card>
      </Panel>
      <div className="creative-memory-main">
        <Panel className="creative-memory-evidence"><div className="creative-memory-card-row"><div><p className="eyebrow">RETRIEVAL</p><h3>Relevant Evidence</h3></div>{retrieval && <Badge tone="quiet">{retrieval.facets.length} facets</Badge>}</div>{!currentGoal ? <p className="form-hint">Select or create a Goal to retrieve cross-goal Evidence.</p> : retrieval ? <><div className="creative-memory-evidence-groups"><div><h4>Positive</h4>{retrieval.positive.length ? retrieval.positive.map((item) => <EvidenceCard key={item.evidence_id} item={item} tone="ready" onInspect={inspectIntervention} onOpenSource={onOpenHistory} />) : <p className="form-hint">No positive Evidence yet.</p>}</div><div><h4>Negative / caution</h4>{retrieval.negative.length ? retrieval.negative.map((item) => <EvidenceCard key={item.evidence_id} item={item} tone="danger" onInspect={inspectIntervention} onOpenSource={onOpenHistory} />) : <p className="form-hint">No negative Evidence yet.</p>}</div><div><h4>Contradictory</h4>{retrieval.mixed_or_contradictory.length ? retrieval.mixed_or_contradictory.map((item) => <EvidenceCard key={`mixed-${item.evidence_id}-${item.intervention_id}`} item={item} tone="warning" onInspect={inspectIntervention} onOpenSource={onOpenHistory} />) : <p className="form-hint">No contradictions detected.</p>}</div></div>{retrieval.unconfirmed_facets.length > 0 && <Notice tone="info">Unconfirmed facets: {retrieval.unconfirmed_facets.join(", ")}</Notice>}</> : <p className="form-hint">Retrieval has not run yet.</p>}
          {memoryDetail && <Card className="creative-memory-detail"><div className="creative-memory-card-row"><div><h4>Evidence & Attribution detail</h4><p className="form-hint">Evidence remains immutable source data; causal Attribution and Intervention reuse state are editable here.</p></div><div className="creative-memory-actions">{(() => { const intervention = memoryDetail.intervention as { deprecated?: boolean; do_not_use?: boolean } | undefined; return <><Button variant="quiet" onClick={() => void patchIntervention({ do_not_use: !intervention?.do_not_use })}>{intervention?.do_not_use ? "Allow intervention reuse" : "Do not use intervention"}</Button><Button variant="quiet" onClick={() => void patchIntervention({ deprecated: !intervention?.deprecated })}>{intervention?.deprecated ? "Restore intervention" : "Deprecate intervention"}</Button></>; })()}<Button variant="quiet" onClick={() => setMemoryDetail(undefined)}>Close</Button></div></div>{Array.isArray(memoryDetail.attributions) && memoryDetail.attributions.length > 0 ? <div className="creative-memory-attributions">{(memoryDetail.attributions as Array<Record<string, unknown>>).map((attribution) => { const id = String(attribution.attribution_id ?? ""); return <Card key={id} className="creative-memory-attribution"><strong>{String(attribution.canonical ?? "Facet attribution")}</strong><label>Direction<Select aria-label={`Attribution ${id} direction`} value={String(attribution.direction ?? "neutral")} onChange={(event) => void patchAttribution(id, { direction: event.target.value as "positive" | "negative" | "mixed" | "neutral" })}><option value="positive">Positive effect</option><option value="negative">Negative effect</option><option value="mixed">Mixed effect</option><option value="neutral">Neutral / unclear</option></Select></label><label>Status<Select aria-label={`Attribution ${id} status`} value={String(attribution.status ?? "hypothesis")} onChange={(event) => void patchAttribution(id, { status: event.target.value as "hypothesis" | "confirmed" | "rejected" | "deprecated" })}><option value="hypothesis">Hypothesis</option><option value="confirmed">Confirmed</option><option value="rejected">Rejected hypothesis</option><option value="deprecated">Deprecated</option></Select></label><label>Confidence<Input aria-label={`Attribution ${id} confidence`} type="number" min="0" max="1" step="0.05" defaultValue={Number(attribution.confidence ?? 0)} onBlur={(event) => void patchAttribution(id, { confidence: Number(event.target.value) })} /></label></Card>; })}</div> : <p className="form-hint">No causal Attribution hypothesis is attached to this Evidence.</p>}<details><summary>Provenance details</summary><pre>{JSON.stringify(memoryDetail, null, 2)}</pre></details></Card>}
        </Panel>
        <Panel className="creative-memory-lessons">
          <div className="creative-memory-card-row"><div><p className="eyebrow">DERIVED KNOWLEDGE</p><h3>Lessons</h3></div><div className="creative-memory-actions"><Button variant="secondary" onClick={() => void draftLessonSuggestion()} loading={busy === "lesson-suggest"} disabled={!currentGoal}>Draft Lesson from Evidence</Button><Badge tone="quiet">{lessons.length}</Badge></div></div>
          {lessonSuggestion && <Card className="creative-memory-lesson-suggestion"><div className="creative-memory-card-row"><div><strong>Lesson candidate</strong><p className="creative-memory-meta">{lessonSuggestion.source} · supporting {lessonSuggestion.supporting_evidence_ids.length} · contradictory {lessonSuggestion.contradictory_evidence_ids.length}</p></div><Badge tone={lessonSuggestion.source === "llm" ? "info" : "quiet"}>{lessonSuggestion.source}</Badge></div><Textarea aria-label="Lesson candidate statement" rows={4} value={lessonSuggestion.statement} onChange={(event) => setLessonSuggestion((value) => value ? { ...value, statement: event.target.value } : value)} /><p className="form-hint">Facets: {lessonSuggestion.facet_canonicals.join(", ") || "not classified"}. This is derived knowledge; raw Evidence remains authoritative.</p><div className="creative-memory-actions"><Button variant="primary" onClick={() => void saveLessonSuggestion()} loading={busy === "lesson-suggest-save"} disabled={!lessonSuggestion.statement.trim() || lessonSuggestion.supporting_evidence_ids.length + lessonSuggestion.contradictory_evidence_ids.length === 0}>Save reviewed Lesson</Button><Button variant="quiet" onClick={() => setLessonSuggestion(undefined)}>Discard candidate</Button></div></Card>}
          {lessonSelection.length >= 2 && <Card className="creative-memory-merge"><h4>Merge selected Lessons</h4><p className="form-hint">Merge creates new derived knowledge; source Lessons remain unchanged.</p><Textarea aria-label="Merged Lesson statement" rows={3} value={mergeStatement} onChange={(event) => setMergeStatement(event.target.value)} placeholder="Write the merged Lesson…" /><Button variant="secondary" onClick={() => void mergeSelectedLessons()} disabled={!mergeStatement.trim()} loading={busy === "lesson-merge"}>Merge {lessonSelection.length} Lessons</Button></Card>}
          {lessons.length ? lessons.map((lesson) => <Card key={lesson.lesson_id} className={`creative-memory-lesson ${lesson.status !== "active" ? "is-muted" : ""}`}>
            <div className="creative-memory-card-row"><div><Checkbox label="Select for merge" aria-label={`Select Lesson ${lesson.lesson_id} for merge`} checked={lessonSelection.includes(lesson.lesson_id)} onChange={(event) => { const checked = event.currentTarget.checked; setLessonSelection((rows) => checked ? [...rows, lesson.lesson_id] : rows.filter((id) => id !== lesson.lesson_id)); }} /><strong>{lesson.facet_canonicals.join(" · ") || "General"}</strong><p className="creative-memory-meta">{lesson.status} · confidence {Math.round((lesson.confidence ?? 0) * 100)}% · updated {readableDate(lesson.updated_at)}</p></div><div className="creative-memory-badges">{lesson.pinned && <Badge tone="ready">Pinned</Badge>}{lesson.do_not_use && <Badge tone="warning">Do not use</Badge>}</div></div>
            <Textarea aria-label={`Lesson ${lesson.lesson_id} statement`} rows={3} value={lessonEdits[lesson.lesson_id] ?? lesson.statement} onChange={(event) => setLessonEdits((rows) => ({ ...rows, [lesson.lesson_id]: event.target.value }))} />
            <div className="creative-memory-scope-editor"><label>Scope<Select aria-label={`Lesson ${lesson.lesson_id} scope`} value={lessonScopeEdits[lesson.lesson_id] ?? lesson.memory_scope?.kind ?? "general"} onChange={(event) => setLessonScopeEdits((rows) => ({ ...rows, [lesson.lesson_id]: event.target.value }))}><option value="general">General</option><option value="project">Project</option><option value="user">User</option><option value="model">Model</option><option value="workflow">Workflow</option><option value="character">Character</option><option value="modality">Modality</option></Select></label>{(lessonScopeEdits[lesson.lesson_id] ?? lesson.memory_scope?.kind ?? "general") !== "general" && <label>Scope reference<Input aria-label={`Lesson ${lesson.lesson_id} scope reference`} value={lessonScopeRefEdits[lesson.lesson_id] ?? ""} onChange={(event) => setLessonScopeRefEdits((rows) => ({ ...rows, [lesson.lesson_id]: event.target.value }))} placeholder="Canonical scope reference" /></label>}<Button variant="quiet" onClick={() => void saveLessonScope(lesson)}>Save scope</Button></div>
            <div className="creative-memory-actions"><Button variant="secondary" disabled={(lessonEdits[lesson.lesson_id] ?? lesson.statement).trim() === lesson.statement.trim()} loading={busy === `lesson:${lesson.lesson_id}`} onClick={() => void patchLesson(lesson, { statement: (lessonEdits[lesson.lesson_id] ?? lesson.statement).trim() })}>Save edit</Button><Button variant="quiet" onClick={() => void patchLesson(lesson, { pinned: !lesson.pinned })}>{lesson.pinned ? "Unpin" : "Pin"}</Button><Button variant="quiet" onClick={() => void patchLesson(lesson, { do_not_use: !lesson.do_not_use })}>{lesson.do_not_use ? "Allow reuse" : "Do not use"}</Button><Button variant="quiet" onClick={() => void patchLesson(lesson, { status: lesson.status === "deprecated" ? "active" : "deprecated" })}>{lesson.status === "deprecated" ? "Restore" : "Deprecate"}</Button><Button variant="quiet" onClick={() => { setSplitLessonId(lesson.lesson_id); setSplitStatements([lesson.statement, ""]); }}>Split</Button><Button variant="danger" onClick={() => void deleteLesson(lesson)}>Delete from reuse</Button></div>
            <p className="form-hint">Supporting {lesson.supporting_evidence_ids?.length ?? 0} · contradictory {lesson.contradictory_evidence_ids?.length ?? 0} · scope {lesson.memory_scope?.kind ?? "general"}</p>
            {lesson.provenance && Object.keys(lesson.provenance).length > 0 && <details><summary>Derivation provenance</summary><pre>{JSON.stringify(lesson.provenance, null, 2)}</pre></details>}
            {splitLessonId === lesson.lesson_id && <Card className="creative-memory-split"><h4>Split Lesson</h4><p className="form-hint">Both new Lessons inherit the source Evidence by default. The source Lesson remains until explicitly deprecated.</p><Textarea aria-label="Split Lesson first statement" rows={2} value={splitStatements[0]} onChange={(event) => setSplitStatements(([, second]) => [event.target.value, second])} /><Textarea aria-label="Split Lesson second statement" rows={2} value={splitStatements[1]} onChange={(event) => setSplitStatements(([first]) => [first, event.target.value])} placeholder="Second independent Lesson…" /><div className="creative-memory-actions"><Button variant="secondary" onClick={() => void splitSelectedLesson()} disabled={splitStatements.some((value) => !value.trim())} loading={busy === "lesson-split"}>Create split Lessons</Button><Button variant="quiet" onClick={() => { setSplitLessonId(undefined); setSplitStatements(["", ""]); }}>Cancel</Button></div></Card>}
          </Card>) : <p className="form-hint">No derived Lessons yet. Evidence remains usable without a Lesson.</p>}
        </Panel>
        <Panel className="creative-memory-feedback-history"><div className="creative-memory-card-row"><div><p className="eyebrow">HUMAN LINEAGE</p><h3>Feedback history</h3></div><Badge tone="quiet">{feedback.length}</Badge></div>{feedback.length ? feedback.map((event) => <Card key={event.feedback_id} className={event.status !== "active" ? "is-muted" : ""}><div className="creative-memory-card-row"><strong>{event.evaluator_type}</strong><Badge tone={event.status === "active" ? "ready" : "quiet"}>{event.status}</Badge></div><p>{event.raw_text}</p><p className="creative-memory-meta">{readableDate(event.created_at)} · {event.claims?.length ?? 0} parsed claim(s) · {event.evidence_quality ?? "observational"}</p>{(event.parser_provider || event.parser_model || event.parser_revision) && <p className="creative-memory-meta">Parser: {[event.parser_provider, event.parser_model, event.parser_revision].filter(Boolean).join(" / ")}{event.parser_confidence !== null && event.parser_confidence !== undefined ? ` · ${Math.round(event.parser_confidence * 100)}%` : ""}</p>}{Boolean(event.claims?.length) && <div className="creative-memory-feedback-claims">{event.claims?.map((claim, index) => <div className="creative-memory-feedback-claim" key={String(claim.claim_id ?? index)}><Badge tone={String(claim.verdict) === "positive" ? "ready" : String(claim.verdict) === "negative" ? "danger" : "quiet"}>{String(claim.verdict ?? "neutral")}</Badge><strong>{String(claim.label ?? claim.canonical ?? "Unclassified")}</strong>{claim.text ? <span>{String(claim.text)}</span> : null}{claim.desired_change ? <small>Desired: {String(claim.desired_change)}</small> : null}{typeof claim.confidence === "number" ? <small>Interpretation confidence {Math.round(claim.confidence * 100)}%</small> : null}</div>)}</div>}{event.status === "active" && <Button variant="quiet" onClick={() => { setCorrectionId(event.feedback_id); setCorrectionText(event.raw_text); }}>Correct interpretation</Button>}</Card>) : <p className="form-hint">No feedback has been recorded for this Goal.</p>}{correctionId && <Card className="creative-memory-correction"><h4>Correct human feedback</h4><p className="form-hint">The old raw event remains in history as superseded. New claims replace its active Evidence.</p><Textarea rows={4} value={correctionText} onChange={(event) => setCorrectionText(event.target.value)} /><div className="creative-memory-actions"><Button variant="primary" onClick={() => void correctFeedback()} disabled={!correctionText.trim()} loading={busy === "correction"}>Save correction</Button><Button variant="quiet" onClick={() => { setCorrectionId(undefined); setCorrectionText(""); }}>Cancel</Button></div></Card>}</Panel>
      </div>
    </div>
  </section>;
}

export interface CreativeMemoryContextPanelProps extends CreativeMemorySharedProps {
  prompt: string;
  setPrompt: (value: string) => void;
  media: "image" | "video";
  artifact?: CreationArtifact;
  onOpenMemory?: () => void;
}

export function CreativeMemoryContextPanel({ apiClient, goals, currentGoalId, onGoalsChange, onCurrentGoalChange, prompt, setPrompt, media, artifact, onOpenMemory }: CreativeMemoryContextPanelProps) {
  const currentGoal = goals.find((goal) => goal.goal_id === currentGoalId) ?? goals[0];
  const [retrieval, setRetrieval] = useState<CreativeMemoryRetrieval>();
  const [candidates, setCandidates] = useState<CreativeMemoryCandidate[]>([]);
  const [selectedCandidate, setSelectedCandidate] = useState<CreativeMemoryCandidate>();
  const [feedbackText, setFeedbackText] = useState("");
  const [busy, setBusy] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const linkedOutputs = useRef(new Set<string>());
  const latestAttemptId = useRef<string>();

  const createGoalFromPrompt = async () => {
    if (!prompt.trim()) return;
    setBusy("goal"); setNotice(undefined);
    try {
      const extracted = await apiClient.extractGoal(prompt.trim());
      const saved = await apiClient.createGoal({ title: extracted.title, description: extracted.description, modality: media, facets: extracted.facets, status: "active" });
      onGoalsChange([saved, ...goals.filter((goal) => goal.goal_id !== saved.goal_id)]); onCurrentGoalChange(saved.goal_id);
      setNotice("Goal and Facets created from the current prompt.");
    } catch (error) { setNotice(error instanceof Error ? error.message : "Goal could not be created."); }
    finally { setBusy(undefined); }
  };

  const loadMemory = useCallback(async () => {
    if (!currentGoal) return;
    setBusy("memory"); setNotice(undefined);
    try {
      const context = memoryContext(currentGoal, prompt);
      const [nextRetrieval, result] = await Promise.all([apiClient.retrieve(context), apiClient.promptCandidates(context)]);
      setRetrieval(nextRetrieval); setCandidates(result.candidates);
      setNotice(result.source === "llm" ? "Candidates use retrieved Evidence through the configured Assistant provider." : "Candidates use deterministic fallback because an Assistant provider was unavailable.");
    } catch (error) { setNotice(error instanceof Error ? error.message : "Relevant Memory could not be loaded."); }
    finally { setBusy(undefined); }
  }, [apiClient, currentGoal, prompt]);

  useEffect(() => { setRetrieval(undefined); setCandidates([]); setSelectedCandidate(undefined); latestAttemptId.current = undefined; }, [currentGoal?.goal_id]);

  useEffect(() => {
    const output = artifact?.latestOutput;
    if (!currentGoal || !output?.runId || !output.outputVersionId || output.status !== "succeeded") return;
    const key = `${currentGoal.goal_id}:${output.outputVersionId}`;
    if (linkedOutputs.current.has(key)) return;
    linkedOutputs.current.add(key);
    void apiClient.linkAttempt({
      goal_id: currentGoal.goal_id,
      run_id: output.runId,
      output_version_id: output.outputVersionId,
      modality: media,
      final_prompt_snapshot: prompt,
      negative_prompt_snapshot: artifact?.negative ?? "",
      context: { modality: media, settings: artifact?.settings ?? {}, reference_count: artifact?.references?.length ?? 0 },
      intervention_ids: selectedCandidate?.intervention_ids ?? [],
      used_memory_ids: [...(selectedCandidate?.evidence_ids ?? []), ...(selectedCandidate?.lesson_ids ?? [])],
      exploration_intervention_ids: selectedCandidate?.kind === "explore" ? selectedCandidate.intervention_ids : [],
      intervention_sources: Object.fromEntries((selectedCandidate?.intervention_ids ?? []).map((id) => [
        id,
        selectedCandidate?.kind === "proven" ? "memory" : selectedCandidate?.kind === "explore" ? "exploration" : "assistant",
      ])),
    }).then((attempt) => { latestAttemptId.current = attempt.attempt_id; setNotice("Generation Attempt linked to the current Goal and immutable Run/OutputVersion."); }).catch((error) => {
      linkedOutputs.current.delete(key); setNotice(error instanceof Error ? error.message : "The generation could not be linked to Creative Memory.");
    });
  }, [apiClient, artifact, currentGoal, media, prompt, selectedCandidate]);

  const applyCandidate = async (candidate: CreativeMemoryCandidate) => {
    const fragment = candidate.prompt_fragment.trim();
    if (!fragment || !currentGoal) return;
    setBusy(`candidate:${candidate.kind}`);
    try {
      let applied = candidate;
      if (candidate.kind !== "proven" || candidate.intervention_ids.length === 0) {
        const evidenceRows = retrieval ? [...retrieval.positive, ...retrieval.negative, ...retrieval.mixed_or_contradictory] : [];
        const sourceEvidence = evidenceRows.find((row) => candidate.evidence_ids.includes(row.evidence_id));
        const semanticConcept = sourceEvidence?.intervention?.semantic_concept
          || currentGoal.facets.find((facet) => facet.canonical)?.canonical
          || `${candidate.kind}_candidate`;
        const created = await apiClient.createIntervention({
          kind: "positive_prompt_fragment",
          semantic_concept: semanticConcept,
          exact_text: fragment,
          snapshot: {
            source: "prompt_candidate",
            candidate_kind: candidate.kind,
            parent_intervention_ids: candidate.intervention_ids,
            evidence_ids: candidate.evidence_ids,
            lesson_ids: candidate.lesson_ids,
          },
        });
        applied = { ...candidate, intervention_ids: [created.intervention_id] };
      }
      setPrompt(prompt.trim() ? `${prompt.trim()}, ${fragment}` : fragment);
      setSelectedCandidate(applied);
      setNotice(`${candidate.title} applied. Memory provenance will be linked when the next canonical Run completes.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Candidate provenance could not be prepared.");
    } finally { setBusy(undefined); }
  };

  const recordFeedback = async () => {
    if (!currentGoal || !feedbackText.trim()) return;
    setBusy("feedback"); setNotice(undefined);
    try {
      const parsed = await apiClient.parseFeedback(feedbackText.trim(), currentGoal.facets, selectedCandidate?.intervention_ids);
      await apiClient.recordFeedback({
        goal_id: currentGoal.goal_id,
        attempt_id: latestAttemptId.current,
        raw_text: feedbackText.trim(),
        evaluator_type: "human_explicit",
        claims: parsed.claims,
        parser_provider: parsed.provider_id,
        parser_model: parsed.model_id,
        parser_revision: parsed.revision_id,
        parser_confidence: parsed.confidence,
        evidence_quality: "observational",
      });
      setFeedbackText("");
      setNotice(`Human feedback saved as ${parsed.claims.length} facet claim(s). Raw text remains authoritative.`);
      await loadMemory();
    } catch (error) { setNotice(error instanceof Error ? error.message : "Feedback could not be saved." ); }
    finally { setBusy(undefined); }
  };

  return <Panel className="creative-memory-context" id="creative-memory-context" aria-label="Creative Memory context">
    <div className="creative-memory-card-row"><div><p className="eyebrow">CREATIVE MEMORY</p><h3>{currentGoal?.title ?? "No active Goal"}</h3></div>{onOpenMemory && <Button variant="quiet" onClick={onOpenMemory}>Manage</Button>}</div>
    {!currentGoal ? <><p className="form-hint">Create a structured Goal from the current prompt. This does not generate or score anything.</p><Button variant="secondary" onClick={() => void createGoalFromPrompt()} disabled={!prompt.trim()} loading={busy === "goal"}>Use prompt as Goal</Button></> : <>
      <div className="creative-memory-facets">{currentGoal.facets.map((facet) => <span className="creative-memory-facet" key={`${facet.canonical}:${facet.label}`}><strong>{facet.label}</strong></span>)}</div>
      <div className="creative-memory-actions"><Button variant="secondary" onClick={() => void loadMemory()} loading={busy === "memory"}>Relevant Memory + candidates</Button><Select aria-label="Current Creative Memory Goal" value={currentGoal.goal_id} onChange={(event) => onCurrentGoalChange(event.target.value)}>{goals.map((goal) => <option key={goal.goal_id} value={goal.goal_id}>{goal.title}</option>)}</Select></div>
      {retrieval && <div className="creative-memory-context-summary"><Badge tone="ready">+{retrieval.positive.length}</Badge><Badge tone="warning">−{retrieval.negative.length}</Badge><Badge tone="quiet">? {retrieval.unconfirmed_facets.length}</Badge>{retrieval.mixed_or_contradictory.length > 0 && <Badge tone="warning">Contradictory {retrieval.mixed_or_contradictory.length}</Badge>}</div>}
      {candidates.length > 0 && <div className="creative-memory-candidates">{candidates.map((candidate) => <Card key={candidate.kind} className={selectedCandidate?.kind === candidate.kind ? "is-selected" : ""}><div className="creative-memory-card-row"><strong>{candidate.title}</strong><Badge tone={candidate.kind === "proven" ? "ready" : candidate.kind === "variation" ? "quiet" : "info"}>{candidate.kind}</Badge></div><p>{candidate.prompt_fragment}</p><small>{candidate.rationale}</small><Button variant="secondary" onClick={() => void applyCandidate(candidate)} loading={busy === `candidate:${candidate.kind}`}>Use candidate</Button></Card>)}</div>}
      <div className="creative-memory-feedback-box"><label className="field-label">Review this output<Textarea aria-label="Creative Memory feedback" rows={3} value={feedbackText} onChange={(event) => setFeedbackText(event.target.value)} placeholder="顔は違うけどカメラの寄り方と反射は良い…" /></label><Button variant="primary" onClick={() => void recordFeedback()} disabled={!feedbackText.trim()} loading={busy === "feedback"}>Save human feedback</Button><p className="form-hint">LLM parses this into separate facet claims, but your original text remains the source record.</p></div>
    </>}
    {notice && <Notice tone="info">{notice}</Notice>}
  </Panel>;
}
