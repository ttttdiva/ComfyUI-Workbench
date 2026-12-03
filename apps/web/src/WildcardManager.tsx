import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PromptComponent, VariationProgramApiClient, WildcardDraft, WildcardFormat } from "./api/variationProgramTypes";

/** Split a simple top-level `{a|b|c}` choice into editable lines. Returns
 * undefined when the template is anything more complex (kept as raw text). */
export function choiceTemplateToLines(template: string): string[] | undefined {
  const trimmed = template.trim();
  if (!trimmed.startsWith("{") || !trimmed.endsWith("}") || trimmed.startsWith("{@")) return trimmed && !/[{}|]/.test(trimmed) ? [trimmed] : undefined;
  const body = trimmed.slice(1, -1);
  const lines: string[] = [];
  let depth = 0;
  let start = 0;
  for (let index = 0; index < body.length; index += 1) {
    const char = body[index];
    if (char === "\\") { index += 1; continue; }
    if (char === "{") depth += 1;
    else if (char === "}") { depth -= 1; if (depth < 0) return undefined; }
    else if (char === "|" && depth === 0) { lines.push(body.slice(start, index)); start = index + 1; }
    else if (char === "$" && body[index + 1] === "$" && depth === 0) return undefined;
  }
  if (depth !== 0) return undefined;
  lines.push(body.slice(start));
  return lines.map((line) => line.replace(/\\\|/g, "|").trim());
}

/** Build the bounded choice template for one-option-per-line text. */
export function linesToChoiceTemplate(text: string): string {
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter((line) => line && !line.startsWith("#"));
  const escaped = lines.map((line) => line.replace(/(?<!\\)\|/g, "\\|"));
  return escaped.length === 1 ? escaped[0] : escaped.length ? `{${escaped.join("|")}}` : "";
}

/** `File.text()` with a FileReader fallback for older WebViews. */
export function readFileText(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("The file could not be read."));
    reader.readAsText(file);
  });
}

type EditorMode = "lines" | "template";

interface EditorState {
  componentId?: string;
  namespacePath: string;
  label: string;
  mode: EditorMode;
  text: string;
}

const EMPTY_EDITOR: EditorState = { namespacePath: "wildcards/", label: "", mode: "lines", text: "" };

function editorFor(component: PromptComponent): EditorState {
  const template = component.latestRevision?.templateSource ?? "";
  const lines = choiceTemplateToLines(template);
  return {
    componentId: component.componentId,
    namespacePath: component.namespacePath,
    label: component.latestRevision?.label ?? component.namespacePath,
    mode: lines ? "lines" : "template",
    text: lines ? lines.join("\n") : template,
  };
}

function operationKey(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export interface WildcardManagerProps {
  apiClient: VariationProgramApiClient;
  /** Shared Prompt Library component list (fragments are wildcards). */
  components: PromptComponent[];
  onComponentsChange: (components: PromptComponent[]) => void;
}

/** Wildcards are Prompt Library fragments. Editing creates a new immutable
 * revision; delete archives the component (restorable). */
export function WildcardManager({ apiClient, components, onComponentsChange }: WildcardManagerProps) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [editor, setEditor] = useState<EditorState>(EMPTY_EDITOR);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [validation, setValidation] = useState<string>();
  const [preview, setPreview] = useState<string[]>();
  const [importFormat, setImportFormat] = useState<WildcardFormat>("txt");
  const [importNamespace, setImportNamespace] = useState("wildcards/imported");
  const [importDrafts, setImportDrafts] = useState<{ items: WildcardDraft[]; errors: string[] }>();
  const fileRef = useRef<HTMLInputElement>(null);

  const wildcards = useMemo(() => components.filter((item) => item.componentKind === "fragment" && item.status === "active"), [components]);
  const filtered = useMemo(() => {
    const needle = query.trim().toLocaleLowerCase();
    return needle ? wildcards.filter((item) => `${item.namespacePath} ${item.latestRevision?.label ?? ""} ${item.latestRevision?.templateSource ?? ""}`.toLocaleLowerCase().includes(needle)) : wildcards;
  }, [query, wildcards]);
  const existingByPath = useMemo(() => new Map(wildcards.map((item) => [item.namespacePath.toLocaleLowerCase(), item])), [wildcards]);
  const template = editor.mode === "lines" ? linesToChoiceTemplate(editor.text) : editor.text.trim();
  const optionCount = editor.mode === "lines" ? editor.text.split(/\r?\n/).filter((line) => line.trim() && !line.trim().startsWith("#")).length : undefined;

  useEffect(() => { setValidation(undefined); setPreview(undefined); }, [editor.text, editor.mode]);

  const replaceComponent = useCallback((next: PromptComponent) => {
    const exists = components.some((item) => item.componentId === next.componentId);
    onComponentsChange(exists ? components.map((item) => (item.componentId === next.componentId ? next : item)) : [next, ...components]);
  }, [components, onComponentsChange]);

  const run = async (label: string, action: () => Promise<void>) => {
    setBusy(true);
    setError(undefined);
    setNotice(undefined);
    try {
      await action();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : `${label} failed.`);
    } finally {
      setBusy(false);
    }
  };

  const validate = () => run("Validation", async () => {
    const result = await apiClient.validateTemplate(template, { componentKind: "fragment", defaultCategory: "positive" });
    setValidation(result.valid ? "Syntax OK" : result.errors.map((issue) => `${issue.message}${issue.line ? ` (line ${issue.line}, column ${issue.column ?? 1})` : ""}`).join(" · "));
  });

  const runPreview = (path: string) => run("Preview", async () => {
    if (!apiClient.expandTemplate) throw new Error("Preview is unavailable on this server.");
    const result = await apiClient.expandTemplate({ templateSource: `__@${path}__`, mode: "sequential", count: 12 });
    setPreview(result.items.map((item) => item.prompt));
  });

  const save = () => run("Save", async () => {
    if (!template) throw new Error("Add at least one option.");
    const metadata = { kind: "generic", mode: editor.mode === "lines" ? "one-of-lines" : "literal" } as const;
    const current = editor.componentId ? components.find((item) => item.componentId === editor.componentId) : undefined;
    if (current) {
      const next = await apiClient.createComponentRevision(current.componentId, { label: editor.label.trim() || current.namespacePath, templateSource: template, defaultCategory: "positive", metadata, expectedLatestRevisionId: current.latestRevisionId, idempotencyKey: operationKey("wildcard-revision") });
      replaceComponent(next);
      setNotice(`Saved revision ${next.latestRevision?.revision ?? ""}`.trim());
    } else {
      const namespacePath = editor.namespacePath.trim().replace(/^\/+|\/+$/g, "").toLocaleLowerCase();
      if (!namespacePath || namespacePath.endsWith("/")) throw new Error("Enter a namespace such as wildcards/colors.");
      if (existingByPath.has(namespacePath)) throw new Error(`__${namespacePath}__ already exists. Select it to add a revision.`);
      const created = await apiClient.createComponent({ componentKind: "fragment", namespacePath, label: editor.label.trim() || namespacePath.split("/").pop() || namespacePath, templateSource: template, defaultCategory: "positive", metadata, idempotencyKey: operationKey("wildcard-create") });
      replaceComponent(created);
      setEditor(editorFor(created));
      setNotice(`Created __${created.namespacePath}__`);
    }
  });

  const archive = () => run("Delete", async () => {
    const current = components.find((item) => item.componentId === editor.componentId);
    if (!current) return;
    const archived = await apiClient.archiveComponent(current.componentId, current.latestRevisionId);
    onComponentsChange(components.map((item) => (item.componentId === archived.componentId ? archived : item)));
    setEditor(EMPTY_EDITOR);
    setNotice(`Archived __${current.namespacePath}__ (restorable from Prompt Library history).`);
  });

  const parseImport = (content: string, format: WildcardFormat, namespacePath: string) => run("Import", async () => {
    if (!apiClient.parseWildcards) throw new Error("Wildcard import is unavailable on this server.");
    setImportDrafts(await apiClient.parseWildcards({ format, namespacePath, content }));
  });

  const commitImport = () => run("Import", async () => {
    if (!importDrafts?.items.length) return;
    const fresh = importDrafts.items.filter((item) => !existingByPath.has(item.namespacePath));
    const updates = importDrafts.items.filter((item) => existingByPath.has(item.namespacePath));
    let next = [...components];
    if (fresh.length) {
      const created = await apiClient.bulkCreateComponents({ components: fresh.map((item) => ({ componentKind: "fragment", namespacePath: item.namespacePath, label: item.label, templateSource: item.templateSource, defaultCategory: "positive", metadata: { kind: "generic", mode: "one-of-lines" } })), idempotencyKey: operationKey("wildcard-import") });
      next = [...created, ...next];
    }
    for (const item of updates) {
      const current = existingByPath.get(item.namespacePath);
      if (!current || current.latestRevision?.templateSource === item.templateSource) continue;
      const revised = await apiClient.createComponentRevision(current.componentId, { label: current.latestRevision?.label ?? item.label, templateSource: item.templateSource, defaultCategory: "positive", metadata: { kind: "generic", mode: "one-of-lines" }, expectedLatestRevisionId: current.latestRevisionId, idempotencyKey: operationKey("wildcard-import-revision") });
      next = next.map((entry) => (entry.componentId === revised.componentId ? revised : entry));
    }
    onComponentsChange(next);
    setNotice(`Imported ${fresh.length} new, updated ${updates.length} existing wildcard${updates.length === 1 ? "" : "s"}.`);
    setImportDrafts(undefined);
  });

  return <details className="library-manager" aria-label="Wildcards" onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}>
    <summary>Wildcards <span className="section-meta">{wildcards.length}</span></summary>
    {open && <>
    <p className="form-hint">Wildcards are Prompt Library snippets referenced as <code>__path__</code> (random) or <code>__@path__</code> (sequential). Inline choices: <code>{"{a|b}"}</code>, weighted <code>{"{3::a|b}"}</code>, pick N <code>{"{2$$a|b|c}"}</code>, range <code>{"{1-3$$a|b|c}"}</code>, sequential <code>{"{@a|b}"}</code>. Code execution, file and network includes are not supported.</p>
    {error && <p className="form-error" role="alert">{error}</p>}
    {notice && <p className="form-hint" role="status">{notice}</p>}
    <div className="library-manager-body">
      <div className="library-manager-editor">
        <label>Search wildcards<input className="studio-input" type="search" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Name, path or option" /></label>
        <button type="button" className="secondary-button tiny" onClick={() => { setEditor(EMPTY_EDITOR); setNotice(undefined); }} disabled={busy}>New wildcard</button>
        <ul className="library-manager-list" aria-label="Wildcard list">
          {filtered.map((item) => <li key={item.componentId}><button type="button" aria-pressed={editor.componentId === item.componentId} onClick={() => { setEditor(editorFor(item)); setNotice(undefined); setError(undefined); }}><span>{item.latestRevision?.label ?? item.namespacePath}</span><small>__{item.namespacePath}__ · r{item.latestRevision?.revision ?? 1}</small></button></li>)}
          {!filtered.length && <li className="form-hint">No wildcards match.</li>}
        </ul>
      </div>
      <form className="library-manager-editor" aria-label="Wildcard editor" onSubmit={(event) => { event.preventDefault(); void save(); }}>
        <div className="library-manager-row">
          <label>Namespace<input className="studio-input" value={editor.namespacePath} readOnly={Boolean(editor.componentId)} onChange={(event) => setEditor((current) => ({ ...current, namespacePath: event.target.value }))} placeholder="wildcards/colors" /></label>
          <label>Name<input className="studio-input" value={editor.label} onChange={(event) => setEditor((current) => ({ ...current, label: event.target.value }))} placeholder="Colors" /></label>
          <label>Format<select className="studio-select" value={editor.mode} onChange={(event) => { const mode = event.target.value as EditorMode; setEditor((current) => ({ ...current, mode, text: mode === "template" ? linesToChoiceTemplate(current.text) : choiceTemplateToLines(current.text)?.join("\n") ?? current.text })); }}><option value="lines">One option per line (TXT)</option><option value="template">Template</option></select></label>
        </div>
        <label>{editor.mode === "lines" ? `Options${optionCount !== undefined ? ` (${optionCount})` : ""}` : "Template"}<textarea className="studio-textarea" rows={10} value={editor.text} onChange={(event) => setEditor((current) => ({ ...current, text: event.target.value }))} placeholder={editor.mode === "lines" ? "red hair\nblue hair\n2::silver hair" : "{red|blue} hair, __wildcards/pose__"} /></label>
        {validation && <p className={validation === "Syntax OK" ? "form-hint" : "form-error"} role="status">{validation}</p>}
        <div className="library-manager-row">
          <button type="submit" className="primary-button" disabled={busy || !template}>{editor.componentId ? "Save revision" : "Create wildcard"}</button>
          <button type="button" className="secondary-button tiny" onClick={() => void validate()} disabled={busy || !template}>Validate</button>
          {editor.componentId && <button type="button" className="secondary-button tiny" onClick={() => void runPreview(editor.namespacePath)} disabled={busy || !apiClient.expandTemplate}>Preview</button>}
          {editor.componentId && <button type="button" className="text-button tiny" onClick={() => void archive()} disabled={busy}>Delete (archive)</button>}
        </div>
        {preview && <ol className="library-manager-preview" aria-label="Wildcard preview">{preview.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ol>}
      </form>
    </div>
    <section className="library-manager-editor" aria-label="Import wildcard file">
      <h4>Import TXT / YAML / JSON</h4>
      <div className="library-manager-row">
        <label>File format<select className="studio-select" value={importFormat} onChange={(event) => setImportFormat(event.target.value as WildcardFormat)}><option value="txt">TXT (one per line)</option><option value="yaml">YAML</option><option value="json">JSON</option></select></label>
        <label>Namespace<input className="studio-input" value={importNamespace} onChange={(event) => setImportNamespace(event.target.value)} /></label>
        <button type="button" className="secondary-button tiny" onClick={() => fileRef.current?.click()} disabled={busy || !apiClient.parseWildcards}>Choose file…</button>
        <input ref={fileRef} className="sr-only" type="file" accept=".txt,.yaml,.yml,.json,text/plain,application/json" aria-label="Wildcard file" onChange={(event) => { const file = event.target.files?.[0]; event.target.value = ""; if (!file) return; const format: WildcardFormat = /\.ya?ml$/i.test(file.name) ? "yaml" : /\.json$/i.test(file.name) ? "json" : "txt"; const namespace = format === "txt" && importNamespace === "wildcards/imported" ? `wildcards/${file.name.replace(/\.[^.]+$/, "").toLocaleLowerCase()}` : importNamespace; setImportFormat(format); setImportNamespace(namespace); void readFileText(file).then((content) => parseImport(content, format, namespace)); }} />
      </div>
      {importDrafts && <div className="library-manager-editor" aria-label="Wildcard import preview">
        {importDrafts.errors.map((item) => <p className="form-error" key={item}>{item}</p>)}
        <ul className="library-manager-preview">{importDrafts.items.map((item) => <li key={item.namespacePath}>__{item.namespacePath}__ · {item.optionCount} option{item.optionCount === 1 ? "" : "s"}{existingByPath.has(item.namespacePath) ? " · new revision" : " · new"}</li>)}</ul>
        <div className="library-manager-row"><button type="button" className="secondary-button tiny" onClick={() => setImportDrafts(undefined)} disabled={busy}>Cancel</button><button type="button" className="primary-button" onClick={() => void commitImport()} disabled={busy || !importDrafts.items.length}>Import {importDrafts.items.length}</button></div>
      </div>}
    </section>
    </>}
  </details>;
}
