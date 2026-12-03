import { useMemo, useState } from "react";
import { parseTagList, searchPrompts, type PromptSearchEntry, type PromptSearchSource } from "./promptSearch";

export interface PromptSearchPanelProps {
  entries: PromptSearchEntry[];
  onUsePrompt?: (prompt: string) => void;
  onSaveAsSnippet?: (entry: PromptSearchEntry) => Promise<void>;
  onCreateVariation?: (entry: PromptSearchEntry) => void;
  onAddToBatch?: (prompts: string[]) => void;
}

/** Search generation history and Prompt Library prompts by included /
 * excluded tags and free text. Results connect to existing Create actions. */
export function PromptSearchPanel({ entries, onUsePrompt, onSaveAsSnippet, onCreateVariation, onAddToBatch }: PromptSearchPanelProps) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState("");
  const [include, setInclude] = useState("");
  const [exclude, setExclude] = useState("");
  const [source, setSource] = useState<PromptSearchSource | "all">("all");
  const [basket, setBasket] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string>();
  const results = useMemo(() => open ? searchPrompts(entries, { text, include: parseTagList(include), exclude: parseTagList(exclude), sources: source === "all" ? undefined : [source] }, 100) : [], [entries, exclude, include, open, source, text]);

  const save = async (entry: PromptSearchEntry) => {
    if (!onSaveAsSnippet) return;
    setBusy(true);
    setNotice(undefined);
    try {
      await onSaveAsSnippet(entry);
      setNotice("Saved as a Prompt Library snippet.");
    } catch (reason) {
      setNotice(reason instanceof Error ? reason.message : "The snippet could not be saved.");
    } finally {
      setBusy(false);
    }
  };

  return <details className="library-manager" aria-label="Prompt Search" onToggle={(event) => setOpen((event.currentTarget as HTMLDetailsElement).open)}>
    <summary>Prompt Search</summary>
    {open && <>
      <p className="form-hint">Searches your generation history and Prompt Library. Tags match weight-insensitively (<code>(red hair:1.2)</code> matches <code>red hair</code>).</p>
      <div className="library-manager-row">
        <label>Text<input className="studio-input" type="search" value={text} onChange={(event) => setText(event.target.value)} placeholder="Any text" /></label>
        <label>Include tags<input className="studio-input" value={include} onChange={(event) => setInclude(event.target.value)} placeholder="1girl, smile" /></label>
        <label>Exclude tags<input className="studio-input" value={exclude} onChange={(event) => setExclude(event.target.value)} placeholder="monochrome" /></label>
        <label>Source<select className="studio-select" value={source} onChange={(event) => setSource(event.target.value as PromptSearchSource | "all")}><option value="all">History + Library</option><option value="history">History</option><option value="library">Prompt Library</option></select></label>
      </div>
      {notice && <p className="form-hint" role="status">{notice}</p>}
      <p className="section-meta" role="status">{results.length} result{results.length === 1 ? "" : "s"}</p>
      <ul className="prompt-search-results" aria-label="Prompt search results">
        {results.map((entry) => <li key={`${entry.source}:${entry.id}`}>
          <div className="prompt-search-meta"><span className="status-badge quiet">{entry.source === "history" ? "History" : "Library"}</span>{entry.label && <strong>{entry.label}</strong>}{entry.count && entry.count > 1 ? <small>×{entry.count}</small> : null}{entry.createdAt && <small>{entry.createdAt.slice(0, 10)}</small>}</div>
          <p className="prompt-search-text">{entry.prompt}</p>
          <div className="library-manager-row">
            {onUsePrompt && <button type="button" className="secondary-button tiny" onClick={() => onUsePrompt(entry.prompt)}>Use prompt</button>}
            {onSaveAsSnippet && entry.source === "history" && <button type="button" className="secondary-button tiny" disabled={busy} onClick={() => void save(entry)}>Save as snippet</button>}
            {onCreateVariation && entry.source === "history" && <button type="button" className="secondary-button tiny" onClick={() => onCreateVariation(entry)}>Create variation</button>}
            {onAddToBatch && <button type="button" className="secondary-button tiny" aria-pressed={basket.includes(entry.prompt)} onClick={() => setBasket((current) => current.includes(entry.prompt) ? current.filter((item) => item !== entry.prompt) : [...current, entry.prompt].slice(0, 100))}>{basket.includes(entry.prompt) ? "In batch" : "Add to batch"}</button>}
          </div>
        </li>)}
      </ul>
      {onAddToBatch && basket.length > 0 && <div className="library-manager-row" role="group" aria-label="Prompt batch">
        <span>{basket.length} prompt{basket.length === 1 ? "" : "s"} in batch</span>
        <button type="button" className="primary-button" onClick={() => { onAddToBatch(basket); setBasket([]); }}>Review batch in Create</button>
        <button type="button" className="text-button tiny" onClick={() => setBasket([])}>Clear</button>
      </div>}
    </>}
  </details>;
}
