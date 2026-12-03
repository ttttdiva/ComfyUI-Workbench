import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Input, NumberInput, SelectMenu, Textarea } from "./StudioPrimitives";
import "./VariationComponentManager.css";
import { StudioApiError } from "./api/client";
import type {
  PromptComponent,
  PromptComponentKind,
  PromptComponentRevision,
  PromptComponentRevisionInput,
  PromptTemplateValidationResult,
  VariationProgramApiClient,
} from "./api/variationProgramTypes";

export interface VariationComponentManagerProps {
  apiClient: VariationProgramApiClient;
  open?: boolean;
  onClose?: () => void;
  onChanged?: (components: PromptComponent[]) => void;
  initialRole?: string;
}

const ROLE_OPTIONS = ["character", "outfit", "pose", "expression", "situation", "composition", "background", "camera", "lighting"];
const splitLabels = (value: string): string[] => Array.from(new Set(value.split(/[\s,]+/).map((item) => item.trim().toLowerCase()).filter(Boolean)));
const errorMessage = (error: unknown): string => error instanceof StudioApiError ? error.message : "The Prompt Component request could not be completed.";

interface FormState {
  roleId: string;
  partySize: number;
  componentKind: PromptComponentKind;
  namespacePath: string;
  label: string;
  templateSource: string;
  negativeTemplateSource: string;
  naturalText: string;
  provides: string;
  requiresAll: string;
  requiresAny: string;
  excludes: string;
  identityVersion: string;
  baseWeight: string;
  qualityScore: string;
  allowDuplicate: boolean;
  mode: "literal" | "one-of-lines";
}

const emptyForm = (roleId = "character"): FormState => ({ roleId, partySize: 1, componentKind: "selectable", namespacePath: "", label: "", templateSource: "", negativeTemplateSource: "", naturalText: "", provides: "", requiresAll: "", requiresAny: "", excludes: "", identityVersion: "", baseWeight: "1", qualityScore: "0.5", allowDuplicate: false, mode: "literal" });

function toRevisionInput(form: FormState, previous?: PromptComponentRevision): PromptComponentRevisionInput {
  // 表示専用のcamelCase projectionを除き、未編集のserver metadataを保持する。
  const projectionKeys = new Set(["allowDuplicate", "identityVersion", "partySizes", "frameCount", "garmentStates", "visibleRegions"]);
  const preserved = Object.fromEntries(Object.entries(previous?.metadata ?? {}).filter(([key]) => !projectionKeys.has(key)));
  const metadata = form.componentKind === "fragment"
    ? { kind: "generic" as const, mode: form.mode, allow_duplicate: form.allowDuplicate }
    : form.roleId === "character"
      ? { kind: "character" as const, mode: form.mode, allow_duplicate_in_scene: form.allowDuplicate, identity_version_id: form.identityVersion.trim() || undefined }
      : form.roleId === "outfit"
        ? { kind: "outfit" as const, mode: form.mode }
        : form.roleId === "pose"
          ? { kind: "pose" as const, party_size: form.partySize, mode: form.mode }
          : { kind: "generic" as const, mode: form.mode };
  return {
    label: form.label.trim(),
    templateSource: form.templateSource.trim(),
    defaultCategory: previous?.defaultCategory ?? "positive",
    positiveSegments: previous?.positiveSegments,
    parameters: previous?.parameters,
    exports: previous?.exports,
    negativeTemplateSource: form.negativeTemplateSource.trim(),
    naturalText: form.naturalText.trim() || null,
    compatibility: { provides: splitLabels(form.provides), requiresAll: splitLabels(form.requiresAll), requiresAny: splitLabels(form.requiresAny), excludes: splitLabels(form.excludes) },
    metadata: { ...preserved, ...metadata },
    baseWeight: Math.max(0.0001, Number(form.baseWeight) || 1),
    qualityScore: Math.max(0, Math.min(1, Number.isFinite(Number(form.qualityScore)) ? Number(form.qualityScore) : 0.5)),
  };
}

function bulkNamespaceSegment(label: string, index: number): string {
  const segment = label.normalize("NFKD").toLowerCase().replace(/[^a-z0-9_.-]+/g, "-").replace(/^-+|-+$/g, "");
  return segment || `item-${index + 1}`;
}

export function VariationComponentManager({ apiClient, open = true, onClose, onChanged, initialRole = "character" }: VariationComponentManagerProps) {
  const [components, setComponents] = useState<PromptComponent[]>([]);
  const [roleFilter, setRoleFilter] = useState("all");
  const [kindFilter, setKindFilter] = useState<"all" | PromptComponentKind>("all");
  const [statusFilter, setStatusFilter] = useState<"active" | "archived">("active");
  const [namespacePrefix, setNamespacePrefix] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [form, setForm] = useState<FormState>(() => emptyForm(initialRole));
  const [editing, setEditing] = useState<PromptComponent>();
  const [validation, setValidation] = useState<PromptTemplateValidationResult>();
  const [bulkText, setBulkText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();

  const refreshGeneration = useRef(0);
  const refresh = useCallback(async () => {
    const generation = ++refreshGeneration.current;
    setBusy(true); setError(undefined);
    try {
      const next = await apiClient.listComponents({ includeRevisions: true });
      if (generation !== refreshGeneration.current) return;
      setComponents(next);
      // 管理画面の検索条件で生成側の候補一覧を置き換えない。
      onChanged?.(next.filter(item => item.status === "active"));
    } catch (reason: unknown) {
      if (generation === refreshGeneration.current) setError(errorMessage(reason));
    } finally {
      if (generation === refreshGeneration.current) setBusy(false);
    }
  }, [apiClient, onChanged]);
  useEffect(() => {
    if (open) void refresh();
    return () => { refreshGeneration.current += 1; };
  }, [open, refresh]);

  const visible = useMemo(() => {
    const query = searchQuery.trim().toLocaleLowerCase();
    return components.filter(item => item.status === statusFilter
      && (roleFilter === "all" || item.roleId === roleFilter)
      && (kindFilter === "all" || item.componentKind === kindFilter)
      && (!namespacePrefix.trim() || item.namespacePath.startsWith(namespacePrefix.trim()))
      && (!query || `${item.latestRevision?.label ?? ""} ${item.namespacePath} ${item.latestRevision?.templateSource ?? ""}`.toLocaleLowerCase().includes(query)));
  }, [components, statusFilter, roleFilter, kindFilter, namespacePrefix, searchQuery]);
  const namespaceTree = useMemo(() => Array.from(new Set(components.map((item) => item.namespacePath.split("/").slice(0, 2).join("/")))).sort(), [components]);
  const update = <K extends keyof FormState>(key: K, value: FormState[K]) => setForm((current) => ({ ...current, [key]: value }));
  const resetForm = () => { setForm(emptyForm(roleFilter === "all" ? initialRole : roleFilter)); setEditing(undefined); setValidation(undefined); };

  const validate = async () => {
    if (!form.templateSource.trim()) return;
    setBusy(true); setError(undefined);
    try { setValidation(await apiClient.validateTemplate(form.templateSource, { componentKind: form.componentKind, roleId: form.componentKind === "selectable" ? form.roleId : undefined, defaultCategory: "positive" })); } catch (reason: unknown) { setError(errorMessage(reason)); } finally { setBusy(false); }
  };

  const save = async () => {
    if (!form.label.trim() || (!form.templateSource.trim() && !form.negativeTemplateSource.trim())) return;
    setBusy(true); setError(undefined); setNotice(undefined);
    try {
      if (editing) {
        await apiClient.createComponentRevision(editing.componentId, { ...toRevisionInput(form, editing.latestRevision), expectedLatestRevisionId: editing.latestRevisionId });
        setNotice("Immutable revision appended.");
      } else {
        await apiClient.createComponent({ componentKind: form.componentKind, roleId: form.componentKind === "selectable" ? form.roleId : undefined, namespacePath: form.namespacePath.trim(), ...toRevisionInput(form) });
        setNotice(form.componentKind === "fragment" ? "Snippet added. Its template remains server-owned." : form.roleId === "character" ? "Character component added. Program and Schema were not changed." : "Prompt Component added.");
      }
      resetForm(); await refresh();
    } catch (reason: unknown) { setError(errorMessage(reason)); } finally { setBusy(false); }
  };

  const bulkCreate = async () => {
    const basePath = form.namespacePath.trim().replace(/\/+$/g, "");
    if (!basePath) { setError("Enter a namespace path before using bulk add."); return; }
    const lines = bulkText.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (!lines.length) return;
    try {
      const components = lines.map((line, index) => {
        const separator = line.indexOf("|");
        if (separator <= 0 || separator === line.length - 1) throw new Error("Bulk rows must use `label | template source`.");
        const label = line.slice(0, separator).trim();
        const templateSource = line.slice(separator + 1).trim();
        if (!label || !templateSource) throw new Error("Bulk rows need both a label and template source.");
        return {
          componentKind: form.componentKind,
          roleId: form.componentKind === "selectable" ? form.roleId : undefined,
          namespacePath: `${basePath}/${bulkNamespaceSegment(label, index)}`,
          ...toRevisionInput({ ...form, label, templateSource }),
        };
      });
      setBusy(true); setError(undefined); setNotice(undefined);
      const created = await apiClient.bulkCreateComponents({ components });
      setBulkText(""); resetForm(); await refresh(); setNotice(`${created.length} components added atomically.`);
    } catch (reason: unknown) { setError(errorMessage(reason)); } finally { setBusy(false); }
  };

  const edit = (component: PromptComponent) => {
    const revision = component.latestRevision;
    if (!revision) return;
    setEditing(component);
    setForm({ roleId: component.roleId ?? "character", partySize: revision.metadata.partySizes?.[0] ?? Number(revision.metadata.party_size ?? 1), componentKind: component.componentKind, namespacePath: component.namespacePath, label: revision.label, templateSource: revision.templateSource, negativeTemplateSource: revision.negativeTemplateSource, naturalText: revision.naturalText ?? "", provides: revision.compatibility.provides.join(", "), requiresAll: revision.compatibility.requiresAll.join(", "), requiresAny: revision.compatibility.requiresAny.join(", "), excludes: revision.compatibility.excludes.join(", "), identityVersion: revision.metadata.identityVersion ?? "", baseWeight: String(revision.baseWeight), qualityScore: String(revision.qualityScore), allowDuplicate: revision.metadata.allowDuplicate === true, mode: revision.metadata.mode === "one-of-lines" ? "one-of-lines" : "literal" });
    setValidation(undefined); setNotice(undefined);
  };

  const toggleArchive = async (component: PromptComponent) => {
    setBusy(true); setError(undefined);
    try { if (component.status === "archived") await apiClient.restoreComponent(component.componentId, component.latestRevisionId); else await apiClient.archiveComponent(component.componentId, component.latestRevisionId); await refresh(); setNotice(component.status === "archived" ? "Component restored." : "Component archived."); } catch (reason: unknown) { setError(errorMessage(reason)); } finally { setBusy(false); }
  };

  if (!open) return null;
  const roles = ROLE_OPTIONS.map(role => ({ value: role, label: role[0].toUpperCase() + role.slice(1) }));
  return <section className="variation-component-manager" aria-label="Prompt Component manager" data-testid="variation-component-manager">
    <header className="variation-library-heading"><h2>素材ライブラリ</h2>{onClose && <button type="button" className="text-button" onClick={onClose}>Close</button>}</header>
    <div className="variation-manager-filters" aria-label="Component filters">
      <label>Role<SelectMenu ariaLabel="Component role filter" value={roleFilter} onValueChange={setRoleFilter} options={[{ value: "all", label: "All roles" }, ...roles]} /></label>
      <label>Type<SelectMenu ariaLabel="Component kind filter" value={kindFilter} onValueChange={value => setKindFilter(value as typeof kindFilter)} options={[{ value: "all", label: "All types" }, { value: "selectable", label: "Selectable" }, { value: "fragment", label: "Snippet" }]} /></label>
      <label>Status<SelectMenu ariaLabel="Component status filter" value={statusFilter} onValueChange={value => setStatusFilter(value as typeof statusFilter)} options={[{ value: "active", label: "Active" }, { value: "archived", label: "Archived" }]} /></label>
      <label>Namespace<Input aria-label="Namespace prefix" value={namespacePrefix} onChange={event => setNamespacePrefix(event.target.value)} placeholder="builtin/pose" /></label>
      <label>Search<Input aria-label="Component search" value={searchQuery} onChange={event => setSearchQuery(event.target.value)} placeholder="label / namespace" /></label>
    </div>
    <div className="variation-manager-layout">
      <div className="variation-manager-list" aria-label="Prompt Component list">
        <div className="section-heading"><h3>{visible.length} components</h3><button type="button" className="text-button" onClick={() => void refresh()} disabled={busy}>Refresh</button></div>
        <details className="variation-namespace-browser"><summary>Namespaces</summary><nav className="variation-namespace-tree" aria-label="Namespace tree"><button type="button" className="text-button" onClick={() => setNamespacePrefix("")}>All namespaces</button>{namespaceTree.map(prefix => <button type="button" className="text-button" key={prefix} onClick={() => setNamespacePrefix(prefix)}>{prefix}/*</button>)}</nav></details>
        {visible.length === 0 && <p className="form-hint">No components match this filter.</p>}
        {visible.map(component => { const revision = component.latestRevision; return <article className="variation-component-row" key={component.componentId}>
          <div><strong>{revision?.label ?? "Component"}</strong><span className="variation-component-path">{component.namespacePath}</span><small>{component.componentKind === "fragment" ? "Snippet" : component.roleId} · v{revision?.revision ?? "?"} · {component.status}</small></div>
          <div className="variation-component-row-actions"><button type="button" className="text-button" onClick={() => edit(component)} disabled={busy || !revision}>Edit revision</button><button type="button" className="text-button" disabled={busy} onClick={() => void toggleArchive(component)}>{component.status === "archived" ? "Restore" : "Archive"}</button></div>
          <details><summary>Revision history ({component.revisions?.length ?? 0})</summary><ul>{(component.revisions ?? []).map(item => <li key={item.componentRevisionId}>v{item.revision} · {item.label} · {item.checksum.slice(0, 12) || "checksum pending"}{item.naturalText && <p>自然文: {item.naturalText}</p>}</li>)}</ul></details>
        </article>; })}
      </div>
      <form className="variation-component-form" onSubmit={event => { event.preventDefault(); void save(); }} noValidate>
        <div className="section-heading"><h3>{editing ? "Append immutable revision" : "素材を追加"}</h3>{editing && <button type="button" className="text-button" onClick={resetForm}>New component</button>}</div>
        <div className="variation-form-grid">
          <label>Type<SelectMenu ariaLabel="Component kind" value={form.componentKind} onValueChange={value => update("componentKind", value as PromptComponentKind)} disabled={Boolean(editing)} options={[{ value: "selectable", label: "Selectable" }, { value: "fragment", label: "Fragment / Snippet" }]} /></label>
          {form.componentKind === "selectable" && <label>Role<SelectMenu ariaLabel="Component role" value={form.roleId} onValueChange={value => update("roleId", value)} disabled={Boolean(editing)} options={roles} /></label>}
        </div>
        {form.componentKind === "selectable" && form.roleId === "pose" && <label>人数<SelectMenu ariaLabel="Pose party size" value={String(form.partySize)} onValueChange={value => update("partySize", Number(value))} options={[1, 2, 3].map(value => ({ value: String(value), label: `${value}人` }))} /></label>}
        <label>Namespace path<Input aria-label="Namespace path" value={form.namespacePath} onChange={event => update("namespacePath", event.target.value)} disabled={Boolean(editing)} placeholder="custom/role/name" required /></label>
        <label>Label<Input aria-label="Component label" value={form.label} onChange={event => update("label", event.target.value)} required /></label>
        <label>Positive template<Textarea aria-label="Positive template" value={form.templateSource} onChange={event => { update("templateSource", event.target.value); setValidation(undefined); }} rows={3} /></label>
        <label>自然文（任意）<Textarea aria-label="自然文" value={form.naturalText} onChange={event => update("naturalText", event.target.value)} rows={3} /></label>
        <label>Negative template<Textarea aria-label="Negative template" value={form.negativeTemplateSource} onChange={event => update("negativeTemplateSource", event.target.value)} rows={2} /></label>
        <details className="variation-library-advanced"><summary>詳細設定</summary>
          <p className="form-hint">Program, Schema, and existing components stay immutable.</p>
          <label>Mode<SelectMenu ariaLabel="Prompt mode" value={form.mode} onValueChange={value => update("mode", value as FormState["mode"])} options={[{ value: "literal", label: "Literal" }, { value: "one-of-lines", label: "One of lines" }]} /></label>
          <div className="variation-form-grid">
            <label>Provides labels<Input aria-label="Provides labels" value={form.provides} onChange={event => update("provides", event.target.value)} /></label>
            <label>Requires all<Input aria-label="Requires all labels" value={form.requiresAll} onChange={event => update("requiresAll", event.target.value)} /></label>
            <label>Requires any<Input aria-label="Requires any labels" value={form.requiresAny} onChange={event => update("requiresAny", event.target.value)} /></label>
            <label>Excludes<Input aria-label="Excludes labels" value={form.excludes} onChange={event => update("excludes", event.target.value)} /></label>
            <label>Weight<NumberInput aria-label="Base weight" min="0.0001" step="0.1" value={form.baseWeight} onChange={event => update("baseWeight", event.target.value)} /></label>
            <label>Quality<NumberInput aria-label="Quality score" min="0" max="1" step="0.05" value={form.qualityScore} onChange={event => update("qualityScore", event.target.value)} /></label>
          </div>
          {form.componentKind === "selectable" && form.roleId === "character" && <label>Identity version<Input aria-label="Identity version" value={form.identityVersion} onChange={event => update("identityVersion", event.target.value)} /></label>}
          {(form.componentKind === "fragment" || form.roleId === "character") && <label className="checkbox-label"><input type="checkbox" aria-label={form.componentKind === "fragment" ? "Allow duplicate Snippet" : "Allow duplicate Character"} checked={form.allowDuplicate} onChange={event => update("allowDuplicate", event.target.checked)} /> Allow duplicate {form.componentKind === "fragment" ? "Snippet" : "Character"}</label>}
        </details>
        {!editing && <details className="variation-library-bulk"><summary>一括追加</summary><label>Bulk components<Textarea aria-label="Bulk components" value={bulkText} onChange={event => setBulkText(event.target.value)} rows={3} placeholder="Label | template source" /></label><button type="button" className="secondary-button" onClick={() => void bulkCreate()} disabled={busy || !bulkText.trim() || !form.namespacePath.trim()}>Bulk add</button></details>}
        <div className="variation-form-actions"><button type="button" className="secondary-button" onClick={() => void validate()} disabled={busy || !form.templateSource.trim()}>Parse / Validate</button><button type="submit" className="primary-button" disabled={busy || (!editing && !form.namespacePath.trim()) || !form.label.trim() || (!form.templateSource.trim() && !form.negativeTemplateSource.trim())}>{editing ? "Append revision" : form.componentKind === "fragment" ? "Add Snippet" : form.roleId === "character" ? "Add Character" : "Add component"}</button></div>
        {validation && <div className={validation.valid ? "variation-validation valid" : "variation-validation invalid"} role={validation.valid ? "status" : "alert"}><strong>{validation.valid ? "Template valid" : "Template invalid"}</strong>{validation.errors.map((item, index) => <p key={`${item.code}-${index}`}>{item.message}{item.line ? ` · line ${item.line}:${item.column ?? 1}` : ""}</p>)}</div>}
        {error && <p className="form-error" role="alert">{error}</p>}{notice && <p className="form-hint" role="status">{notice}</p>}
      </form>
    </div>
  </section>;
}
