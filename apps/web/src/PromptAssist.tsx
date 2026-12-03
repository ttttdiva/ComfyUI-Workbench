import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
  type RefObject,
  type TextareaHTMLAttributes,
} from "react";
import type { TagDictionaryApiClient, TagEntry } from "./api/tagDictionaryClient";
import {
  activePromptFragment,
  adjustPromptWeight,
  cleanPromptWhitespace,
  dedupePromptTags,
  findPromptMatches,
  insertCompletedTag,
  joinPromptLines,
  movePromptLines,
  movePromptTag,
  normalizePromptDelimiters,
  promptTagKeyAt,
  promptTagKeys,
  replaceAllPromptMatches,
  replacePromptMatch,
  splitPromptToLines,
  toggleCommentLines,
  type PromptTextEdit,
  type PromptWeightSyntax,
} from "./promptText";
import "./PromptAssist.css";

/** Prompt Assist configuration shared by every prompt field in a subtree. */
export interface PromptAssistSettings {
  tagDictionary?: TagDictionaryApiClient;
  weightSyntax: PromptWeightSyntax;
}

const PromptAssistContext = createContext<PromptAssistSettings>({ weightSyntax: "a1111" });

export function PromptAssistProvider({ value, children }: { value: PromptAssistSettings; children: ReactNode }) {
  return <PromptAssistContext.Provider value={value}>{children}</PromptAssistContext.Provider>;
}

export function usePromptAssistSettings(): PromptAssistSettings {
  return useContext(PromptAssistContext);
}

/** Provider-family to weight syntax. Only NovelAI uses `n::tag::`. */
export function promptWeightSyntaxFor(providerFamily: string | undefined): PromptWeightSyntax {
  return /novel\s*ai/i.test(providerFamily ?? "") ? "novelai" : "a1111";
}

/** Escape literal parentheses for A1111/Comfy prompts, where `()` means weight. */
export function promptSpelling(entry: Pick<TagEntry, "display">, syntax: PromptWeightSyntax): string {
  return syntax === "a1111" ? entry.display.replace(/(?<!\\)([()])/g, "\\$1") : entry.display;
}

function applyEdit(textarea: HTMLTextAreaElement | null, edit: PromptTextEdit, onChange: (value: string) => void) {
  onChange(edit.text);
  if (!textarea) return;
  window.requestAnimationFrame(() => {
    textarea.focus();
    try { textarea.setSelectionRange(edit.selectionStart, edit.selectionEnd); } catch { /* detached */ }
  });
}

/** Keyboard shortcuts shared by every prompt field: Ctrl/Cmd+↑/↓ weight,
 * Ctrl/Cmd+/ comment, Alt+↑/↓ move lines, Alt+←/→ move tag. */
export function handlePromptShortcut(event: KeyboardEvent<HTMLTextAreaElement>, value: string, onChange: (value: string) => void, syntax: PromptWeightSyntax): boolean {
  const textarea = event.currentTarget;
  const start = textarea.selectionStart ?? value.length;
  const end = textarea.selectionEnd ?? start;
  const mod = event.ctrlKey || event.metaKey;
  let edit: PromptTextEdit | undefined;
  if (mod && !event.altKey && (event.key === "ArrowUp" || event.key === "ArrowDown")) edit = adjustPromptWeight(value, start, end, event.key === "ArrowUp" ? 0.1 : -0.1, syntax);
  else if (mod && !event.altKey && event.key === "/") edit = toggleCommentLines(value, start, end);
  else if (event.altKey && !mod && (event.key === "ArrowUp" || event.key === "ArrowDown")) edit = movePromptLines(value, start, end, event.key === "ArrowUp" ? -1 : 1);
  else if (event.altKey && !mod && event.shiftKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) edit = movePromptTag(value, start, event.key === "ArrowLeft" ? -1 : 1);
  if (!edit) return false;
  event.preventDefault();
  event.stopPropagation();
  if (edit.text !== value || edit.selectionStart !== start) applyEdit(textarea, edit, onChange);
  return true;
}

function compactCount(value: number): string {
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(1)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(value >= 10_000 ? 0 : 1)}k`;
  return value ? String(value) : "";
}

export interface TagAutocompleteState {
  /** Call after text/caret changes (change, click, keyup). */
  refresh: (text: string, cursor: number, composing?: boolean) => void;
  /** Returns true when the key was consumed by the suggestion list. */
  onKeyDown: (event: KeyboardEvent<HTMLTextAreaElement>) => boolean;
  close: () => void;
  open: boolean;
  popup: ReactNode;
  inputProps: Pick<TextareaHTMLAttributes<HTMLTextAreaElement>, "aria-autocomplete" | "aria-controls" | "aria-activedescendant" | "aria-expanded">;
}

const MIN_QUERY = 2;

export function useTagAutocomplete({ value, onChange, textareaRef, disabled = false }: {
  value: string;
  onChange: (value: string) => void;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  disabled?: boolean;
}): TagAutocompleteState {
  const { tagDictionary, weightSyntax } = usePromptAssistSettings();
  const listId = useId();
  const [items, setItems] = useState<TagEntry[]>([]);
  const [active, setActive] = useState(0);
  const [fragment, setFragment] = useState<{ query: string; start: number; end: number }>();
  const requestRef = useRef(0);
  const timerRef = useRef<number>();
  const valueRef = useRef(value);
  valueRef.current = value;

  const close = useCallback(() => {
    requestRef.current += 1;
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    setItems([]);
    setFragment(undefined);
    setActive(0);
  }, []);

  useEffect(() => () => { if (timerRef.current !== undefined) window.clearTimeout(timerRef.current); }, []);

  const refresh = useCallback((text: string, cursor: number, composing = false) => {
    if (!tagDictionary || disabled || composing) { if (!composing) close(); return; }
    const next = activePromptFragment(text, cursor);
    const query = next?.query.trim() ?? "";
    // CJK aliases are meaningful from a single character.
    if (!next || (query.length < MIN_QUERY && !/[^\p{ASCII}]/u.test(query)) || !query) { close(); return; }
    setFragment(next);
    const ticket = ++requestRef.current;
    if (timerRef.current !== undefined) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => {
      void tagDictionary.suggest(query, { limit: 10 }).then((result) => {
        if (ticket !== requestRef.current) return;
        const exact = result.length === 1 && result[0].display.toLocaleLowerCase() === query.toLocaleLowerCase();
        setItems(exact ? [] : result);
        setActive(0);
      }).catch(() => { if (ticket === requestRef.current) setItems([]); });
    }, 120);
  }, [close, disabled, tagDictionary]);

  const commit = useCallback((entry: TagEntry) => {
    if (!fragment) return;
    const edit = insertCompletedTag(valueRef.current, fragment, promptSpelling(entry, weightSyntax));
    close();
    applyEdit(textareaRef.current, edit, onChange);
  }, [close, fragment, onChange, textareaRef, weightSyntax]);

  const open = items.length > 0 && fragment !== undefined;
  const onKeyDown = useCallback((event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!open) return false;
    const composing = Boolean((event.nativeEvent as unknown as { isComposing?: boolean }).isComposing) || event.keyCode === 229;
    if (composing) return false;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActive((index) => (index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length);
      return true;
    }
    if ((event.key === "Enter" && !event.ctrlKey && !event.metaKey && !event.shiftKey) || (event.key === "Tab" && !event.shiftKey)) {
      event.preventDefault();
      event.stopPropagation();
      commit(items[active] ?? items[0]);
      return true;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      close();
      return true;
    }
    return false;
  }, [active, close, commit, items, open]);

  const popup = open ? <div className="prompt-assist-suggestions" id={listId} role="listbox" aria-label="Tag suggestions">
    {items.map((entry, index) => <div
      key={entry.name}
      id={`${listId}-${index}`}
      role="option"
      aria-selected={index === active}
      className={index === active ? "prompt-assist-suggestion active" : "prompt-assist-suggestion"}
      onMouseDown={(event) => event.preventDefault()}
      onClick={() => commit(entry)}
    >
      <span className="prompt-assist-suggestion-name">{entry.favorite && <span aria-label="Favorite" className="prompt-assist-star">★</span>}{entry.display}</span>
      {entry.matched && <small className="prompt-assist-suggestion-alias">{entry.matched}</small>}
      {!entry.matched && entry.jaAliases[0] && <small className="prompt-assist-suggestion-alias">{entry.jaAliases[0]}</small>}
      <span className="prompt-assist-suggestion-meta" data-category={entry.category}>{entry.category}{entry.postCount ? ` · ${compactCount(entry.postCount)}` : ""}</span>
    </div>)}
  </div> : null;

  return {
    refresh,
    onKeyDown,
    close,
    open,
    popup,
    inputProps: {
      "aria-autocomplete": "list",
      "aria-expanded": open,
      "aria-controls": open ? listId : undefined,
      "aria-activedescendant": open ? `${listId}-${active}` : undefined,
    },
  };
}

type ToolNotice = { tone: "info" | "error"; text: string } | undefined;

export interface PromptToolsPanelProps {
  value: string;
  onChange: (value: string) => void;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
  label: string;
  onClose?: () => void;
}

/** On-demand Prompt Tools: formatting, weights, movement, search/replace,
 * and related tags. It never changes the prompt without a user action. */
export function PromptToolsPanel({ value, onChange, textareaRef, label, onClose }: PromptToolsPanelProps) {
  const { tagDictionary, weightSyntax } = usePromptAssistSettings();
  const [notice, setNotice] = useState<ToolNotice>();
  const [undoValue, setUndoValue] = useState<string>();
  const [search, setSearch] = useState("");
  const [replacement, setReplacement] = useState("");
  const [caseSensitive, setCaseSensitive] = useState(false);
  const [wholeTag, setWholeTag] = useState(false);
  const [matchIndex, setMatchIndex] = useState(0);
  const [related, setRelated] = useState<TagEntry[]>();
  const [relatedFor, setRelatedFor] = useState<string>();
  const [relatedBusy, setRelatedBusy] = useState(false);
  const searchId = useId();

  const matches = useMemo(() => findPromptMatches(value, search, { caseSensitive, wholeTag }), [caseSensitive, search, value, wholeTag]);
  const currentMatch = matches.length ? Math.min(matchIndex, matches.length - 1) : -1;

  const selection = () => {
    const textarea = textareaRef.current;
    const start = textarea?.selectionStart ?? value.length;
    return { start, end: textarea?.selectionEnd ?? start };
  };
  const commit = (next: PromptTextEdit | string, message?: string) => {
    const edit = typeof next === "string" ? { text: next, selectionStart: Math.min(selection().start, next.length), selectionEnd: Math.min(selection().start, next.length) } : next;
    if (edit.text === value) { setNotice({ tone: "info", text: message ? `${message} (no change)` : "No change" }); return; }
    setUndoValue(value);
    applyEdit(textareaRef.current, edit, onChange);
    if (message) setNotice({ tone: "info", text: message });
  };
  const selectMatch = (index: number) => {
    const match = matches[index];
    const textarea = textareaRef.current;
    setMatchIndex(index);
    if (!match || !textarea) return;
    textarea.focus();
    textarea.setSelectionRange(match.start, match.end);
  };
  const loadRelated = async () => {
    if (!tagDictionary) return;
    const { start } = selection();
    const focus = promptTagKeyAt(value, start);
    const context = promptTagKeys(value);
    const ordered = focus ? [...context.filter((item) => item !== focus), focus] : context;
    if (!ordered.length) { setRelated([]); setRelatedFor(undefined); return; }
    setRelatedBusy(true);
    try {
      setRelated(await tagDictionary.related(ordered.slice(-24).map((item) => item.replace(/ /g, "_")), { limit: 16 }));
      setRelatedFor(focus);
      setNotice(undefined);
    } catch (error) {
      setNotice({ tone: "error", text: error instanceof Error ? error.message : "Related tags are unavailable." });
    } finally {
      setRelatedBusy(false);
    }
  };
  const insertRelated = (entry: TagEntry) => {
    const { start } = selection();
    // Insert after the tag at the cursor (or at the end) as a new tag.
    const lineEnd = value.indexOf("\n", start);
    const tokenEnd = (() => {
      const comma = value.indexOf(",", start);
      const candidates = [comma, lineEnd].filter((item) => item >= 0);
      return candidates.length ? Math.min(...candidates) : value.length;
    })();
    const spelling = promptSpelling(entry, weightSyntax);
    const before = value.slice(0, tokenEnd).replace(/\s+$/, "");
    const after = value.slice(tokenEnd);
    const joiner = before && !/[,\n]$/.test(before) ? ", " : before.endsWith(",") ? " " : "";
    const text = `${before}${joiner}${spelling}${after.startsWith(",") || after.startsWith("\n") || !after ? "" : ", "}${after}`;
    const position = before.length + joiner.length + spelling.length;
    commit({ text, selectionStart: position, selectionEnd: position }, `Added ${entry.display}`);
    setRelated((current) => current?.filter((item) => item.name !== entry.name));
  };

  return <section className="prompt-tools-panel" aria-label={`${label} tools`} onKeyDown={(event) => { if (event.key === "Escape" && onClose) { event.stopPropagation(); onClose(); textareaRef.current?.focus(); } }}>
    <div className="prompt-tools-row" role="toolbar" aria-label={`${label} formatting`}>
      <button type="button" className="secondary-button tiny" onClick={() => { const result = dedupePromptTags(value); commit(result.text, result.removed.length ? `Removed ${result.removed.length} duplicate tag${result.removed.length === 1 ? "" : "s"}` : "No duplicate tags"); }}>Dedupe</button>
      <button type="button" className="secondary-button tiny" onClick={() => commit(cleanPromptWhitespace(value), "Cleaned whitespace")}>Clean</button>
      <button type="button" className="secondary-button tiny" onClick={() => commit(normalizePromptDelimiters(value), "Normalized delimiters")}>Delimiters</button>
      <button type="button" className="secondary-button tiny" onClick={() => commit(splitPromptToLines(value), "One tag per line")}>Split lines</button>
      <button type="button" className="secondary-button tiny" onClick={() => commit(joinPromptLines(value), "Joined lines")}>Join lines</button>
      <button type="button" className="secondary-button tiny" title="Ctrl+/" aria-keyshortcuts="Control+/" onClick={() => { const { start, end } = selection(); commit(toggleCommentLines(value, start, end)); }}>Comment</button>
      <span className="prompt-tools-group" role="group" aria-label="Weight">
        <button type="button" className="secondary-button tiny" aria-label="Decrease weight" title="Ctrl+↓" onClick={() => { const { start, end } = selection(); commit(adjustPromptWeight(value, start, end, -0.1, weightSyntax)); }}>−W</button>
        <button type="button" className="secondary-button tiny" aria-label="Increase weight" title="Ctrl+↑" onClick={() => { const { start, end } = selection(); commit(adjustPromptWeight(value, start, end, 0.1, weightSyntax)); }}>+W</button>
      </span>
      <span className="prompt-tools-group" role="group" aria-label="Move">
        <button type="button" className="secondary-button tiny" aria-label="Move tag left" title="Alt+Shift+←" onClick={() => commit(movePromptTag(value, selection().start, -1))}>Tag ←</button>
        <button type="button" className="secondary-button tiny" aria-label="Move tag right" title="Alt+Shift+→" onClick={() => commit(movePromptTag(value, selection().start, 1))}>Tag →</button>
        <button type="button" className="secondary-button tiny" aria-label="Move line up" title="Alt+↑" onClick={() => { const { start, end } = selection(); commit(movePromptLines(value, start, end, -1)); }}>Line ↑</button>
        <button type="button" className="secondary-button tiny" aria-label="Move line down" title="Alt+↓" onClick={() => { const { start, end } = selection(); commit(movePromptLines(value, start, end, 1)); }}>Line ↓</button>
      </span>
      {undoValue !== undefined && <button type="button" className="text-button tiny" onClick={() => { const previous = undoValue; setUndoValue(undefined); applyEdit(textareaRef.current, { text: previous, selectionStart: previous.length, selectionEnd: previous.length }, onChange); setNotice({ tone: "info", text: "Reverted last tool change" }); }}>Undo tool</button>}
    </div>
    <div className="prompt-tools-row prompt-tools-search" role="search" aria-label={`${label} search and replace`}>
      <label className="sr-only" htmlFor={`${searchId}-find`}>Find</label>
      <input id={`${searchId}-find`} className="studio-input" type="search" value={search} placeholder="Find" onChange={(event) => { setSearch(event.target.value); setMatchIndex(0); }} onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); if (matches.length) selectMatch((currentMatch + (event.shiftKey ? -1 : 1) + matches.length) % matches.length); } }} />
      <label className="sr-only" htmlFor={`${searchId}-replace`}>Replace with</label>
      <input id={`${searchId}-replace`} className="studio-input" value={replacement} placeholder="Replace" onChange={(event) => setReplacement(event.target.value)} />
      <span className="prompt-tools-count" role="status" aria-live="polite">{search ? `${matches.length ? currentMatch + 1 : 0}/${matches.length}` : ""}</span>
      <button type="button" className="secondary-button tiny" aria-label="Previous match" disabled={!matches.length} onClick={() => selectMatch((currentMatch - 1 + matches.length) % matches.length)}>↑</button>
      <button type="button" className="secondary-button tiny" aria-label="Next match" disabled={!matches.length} onClick={() => selectMatch((currentMatch + 1) % matches.length)}>↓</button>
      <button type="button" className="secondary-button tiny" disabled={!matches.length} onClick={() => { const match = matches[currentMatch]; if (match) commit(replacePromptMatch(value, match, replacement), "Replaced 1 match"); }}>Replace</button>
      <button type="button" className="secondary-button tiny" disabled={!matches.length} onClick={() => { const result = replaceAllPromptMatches(value, search, replacement, { caseSensitive, wholeTag }); commit(result.text, `Replaced ${result.count} match${result.count === 1 ? "" : "es"}`); }}>Replace all</button>
      <label className="prompt-tools-check"><input type="checkbox" checked={caseSensitive} onChange={(event) => setCaseSensitive(event.target.checked)} />Aa</label>
      <label className="prompt-tools-check"><input type="checkbox" checked={wholeTag} onChange={(event) => setWholeTag(event.target.checked)} />Whole tag</label>
    </div>
    {tagDictionary && <div className="prompt-tools-row prompt-tools-related" aria-label={`${label} related tags`}>
      <button type="button" className="secondary-button tiny" disabled={relatedBusy} onClick={() => void loadRelated()}>{relatedBusy ? "Loading…" : "Related tags"}</button>
      {related && relatedFor && <small className="form-hint">for “{relatedFor}”</small>}
      {related?.length === 0 && <small className="form-hint" role="status">No related tags.</small>}
      {related?.map((entry) => <button type="button" key={entry.name} className="prompt-tools-chip" data-category={entry.category} title={entry.jaAliases[0] ?? entry.category} onClick={() => insertRelated(entry)}>+ {entry.display}</button>)}
    </div>}
    {notice && <p className={notice.tone === "error" ? "form-error" : "form-hint"} role={notice.tone === "error" ? "alert" : "status"}>{notice.text}</p>}
  </section>;
}

export interface PromptAssistTextareaProps extends Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, "value" | "onChange"> {
  value: string;
  onValueChange: (value: string) => void;
  /** Accessible name of the field, reused by the tools panel. */
  label: string;
  textareaRef?: RefObject<HTMLTextAreaElement | null>;
  /** Hide the Tools toggle for compact embeddings. */
  tools?: boolean;
}

/** Plain textarea with tag autocomplete, prompt shortcuts and on-demand tools. */
export function PromptAssistTextarea({ value, onValueChange, label, textareaRef, tools = true, onKeyDown, disabled, className, ...rest }: PromptAssistTextareaProps) {
  const { weightSyntax } = usePromptAssistSettings();
  const innerRef = useRef<HTMLTextAreaElement | null>(null);
  const ref = (textareaRef ?? innerRef) as RefObject<HTMLTextAreaElement | null>;
  const [toolsOpen, setToolsOpen] = useState(false);
  const [composing, setComposing] = useState(false);
  const autocomplete = useTagAutocomplete({ value, onChange: onValueChange, textareaRef: ref, disabled });
  const panelId = useId();
  return <div className="prompt-assist-field">
    <div className="prompt-assist-input">
      <textarea
        {...rest}
        {...autocomplete.inputProps}
        ref={ref as RefObject<HTMLTextAreaElement>}
        className={className}
        value={value}
        disabled={disabled}
        onChange={(event) => { onValueChange(event.target.value); autocomplete.refresh(event.target.value, event.target.selectionStart ?? event.target.value.length, composing); }}
        onCompositionStart={() => setComposing(true)}
        onCompositionEnd={(event) => { setComposing(false); autocomplete.refresh(event.currentTarget.value, event.currentTarget.selectionStart ?? event.currentTarget.value.length); }}
        onBlur={() => autocomplete.close()}
        onKeyDown={(event) => {
          if (autocomplete.onKeyDown(event)) return;
          if (handlePromptShortcut(event, value, onValueChange, weightSyntax)) return;
          onKeyDown?.(event);
        }}
      />
      {autocomplete.popup}
    </div>
    {tools && <div className="prompt-assist-actions">
      <button type="button" className="text-button tiny prompt-tools-toggle" aria-expanded={toolsOpen} aria-controls={toolsOpen ? panelId : undefined} disabled={disabled} onClick={() => setToolsOpen((open) => !open)}>{toolsOpen ? "Hide edit tools" : "Edit tools"}</button>
    </div>}
    {tools && toolsOpen && <div id={panelId}><PromptToolsPanel value={value} onChange={onValueChange} textareaRef={ref} label={label} onClose={() => setToolsOpen(false)} /></div>}
  </div>;
}
