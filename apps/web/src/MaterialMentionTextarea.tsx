import { useEffect, useId, useRef, useState, type TextareaHTMLAttributes } from "react";
import "./PromptAssist.css";

import type { MaterialMention } from "./api/variationProgramTypes";
import { scopedMediaRoute, type ProtectedMediaLoader } from "./Gallery";
import { MaterialThumbnail } from "./MaterialThumbnail";
import type { MaterialBinding } from "./materialBindings";

export type { MaterialBinding } from "./materialBindings";

export function materialThumbnailUrl(assetId: string): string | undefined {
  return scopedMediaRoute(`/api/v1/assets/${assetId}/thumbnail`);
}
export function materialContentUrl(assetId: string): string | undefined {
  return scopedMediaRoute(`/api/v1/assets/${assetId}/content`);
}
export const foldMaterialHandle = (value: string) => value.normalize("NFKC").toLowerCase().replace(/ß/g, "ss").replace(/ς/g, "σ");
/** Only a complete handle counts: a shorter handle must not match the prefix of another. */
export function retainMaterialBindings(text: string, bindings: MaterialBinding[]): MaterialBinding[] {
  const words = Array.from(text.matchAll(/@([\p{L}\p{N}_-]+)/gu), (match) => foldMaterialHandle(match[1]));
  return bindings.filter((binding) => words.includes(foldMaterialHandle(binding.handle)));
}
/** 本文にあって binding されていない `@handle`（fold 済み・重複なし）。 */
export function unboundMaterialHandles(text: string, bindings: MaterialBinding[]): string[] {
  const bound = new Set(bindings.map((binding) => foldMaterialHandle(binding.handle)));
  return [...new Set(Array.from(text.matchAll(/@([\p{L}\p{N}_-]+)/gu), (match) => foldMaterialHandle(match[1])))].filter((handle) => !bound.has(handle));
}
export function mentionFragment(text: string, cursor: number): { start: number; end: number; query: string } | undefined {
  const prefix = text.slice(0, cursor);
  const match = /@([\p{L}\p{N}_-]*)$/u.exec(prefix);
  if (!match) return undefined;
  return { start: cursor - match[0].length, end: cursor, query: match[1] };
}
export function insertMaterialMention(text: string, fragment: { start: number; end: number }, handle: string) {
  const insert = `@${handle} `;
  return { value: text.slice(0, fragment.start) + insert + text.slice(fragment.end), cursor: fragment.start + insert.length };
}

export interface MaterialMentionTextareaProps extends Omit<TextareaHTMLAttributes<HTMLTextAreaElement>, "value" | "onChange"> {
  value: string;
  onValueChange(value: string): void;
  bindings: MaterialBinding[];
  onBindingsChange(bindings: MaterialBinding[]): void;
  searchMentions(query: string): Promise<MaterialMention[]>;
  onMentionSelected?(mention: MaterialMention): void;
  thumbnailUrl?(assetId: string): string | undefined;
  loadAssetMedia?: ProtectedMediaLoader;
}
export function MaterialMentionTextarea({ value, onValueChange, bindings, onBindingsChange, searchMentions, onMentionSelected, thumbnailUrl = materialThumbnailUrl, loadAssetMedia, onKeyDown, onBlur, onCompositionStart, onCompositionEnd, ...props }: MaterialMentionTextareaProps) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const composing = useRef(false);
  const ticket = useRef(0);
  const id = useId();
  const [items, setItems] = useState<MaterialMention[]>([]);
  const [active, setActive] = useState(0);
  const [loading, setLoading] = useState(false);
  const [fragment, setFragment] = useState<ReturnType<typeof mentionFragment>>();
  const close = () => { ticket.current++; setItems([]); setFragment(undefined); };
  useEffect(() => () => { ticket.current++; }, []);
  // 画面切替・History 復元などで本文だけが戻り binding が失われた場合に、登録済み素材と
  // handle が完全一致（候補がちょうど 1 件）するものだけを再 bind する。未登録の @名前は素通し。
  const latest = useRef({ value, bindings, onBindingsChange, searchMentions });
  latest.current = { value, bindings, onBindingsChange, searchMentions };
  const recoveryTried = useRef(new Set<string>());
  useEffect(() => {
    const missing = unboundMaterialHandles(value, bindings).filter((handle) => !recoveryTried.current.has(handle));
    if (!missing.length) return;
    const timer = setTimeout(() => {
      for (const handle of missing) {
        recoveryTried.current.add(handle);
        void latest.current.searchMentions(handle).then((result) => {
          const exact = result.filter((item) => typeof item.handle === "string" && foldMaterialHandle(item.handle) === handle);
          if (exact.length !== 1) return;
          const current = latest.current;
          if (!unboundMaterialHandles(current.value, current.bindings).includes(handle)) return;
          const item = exact[0];
          current.onBindingsChange([...retainMaterialBindings(current.value, current.bindings), { handle: item.handle, component_id: item.componentId, component_revision_id: item.latestRevisionId, checksum: item.checksum }].slice(-8));
        }).catch(() => { recoveryTried.current.delete(handle); });
      }
    }, 400);
    return () => clearTimeout(timer);
  }, [value, bindings]);
  const refresh = (text: string, cursor: number) => {
    if (composing.current) { close(); return; }
    const next = mentionFragment(text, cursor);
    if (!next) { close(); return; }
    setFragment(next);
    setItems([]); setLoading(true);
    const request = ++ticket.current;
    void searchMentions(next.query).then((result) => {
      if (ticket.current !== request) return;
      setItems(result.filter((item) => typeof item.handle === "string" && item.handle.trim().length > 0).sort((a, b) => rank(a) - rank(b)));
      setActive(0); setLoading(false);
    }).catch(() => { if (ticket.current === request) { setItems([]); setLoading(false); } });
  };
  const commit = (item: MaterialMention) => {
    if (!fragment) return;
    const edit = insertMaterialMention(value, fragment, item.handle);
    const pin = { handle: item.handle, component_id: item.componentId, component_revision_id: item.latestRevisionId, checksum: item.checksum };
    onValueChange(edit.value);
    onBindingsChange([...retainMaterialBindings(edit.value, bindings).filter((binding) => foldMaterialHandle(binding.handle) !== foldMaterialHandle(item.handle)), pin].slice(-8));
    onMentionSelected?.(item);
    close();
    requestAnimationFrame(() => { ref.current?.focus(); ref.current?.setSelectionRange(edit.cursor, edit.cursor); });
  };
  const open = Boolean(fragment && !loading);
  return <div className="prompt-assist-field"><div className="prompt-assist-input">
    <textarea {...props} ref={ref} value={value} aria-autocomplete="list" aria-expanded={open} aria-controls={open ? id : undefined} aria-activedescendant={open && items.length ? `${id}-${active}` : undefined}
      onChange={(event) => { const text = event.target.value; onValueChange(text); const retained = retainMaterialBindings(text, bindings); if (retained.length !== bindings.length) onBindingsChange(retained); refresh(text, event.target.selectionStart ?? text.length); }}
      onCompositionStart={(event) => { composing.current = true; close(); onCompositionStart?.(event); }}
      onCompositionEnd={(event) => { composing.current = false; refresh(event.currentTarget.value, event.currentTarget.selectionStart ?? event.currentTarget.value.length); onCompositionEnd?.(event); }}
      onBlur={(event) => { close(); onBlur?.(event); }}
      onKeyDown={(event) => {
        if (!composing.current && !event.nativeEvent.isComposing && event.keyCode !== 229 && open) {
          if (items.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) { event.preventDefault(); setActive((index) => (index + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length); return; }
          if (items.length && event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey) { event.preventDefault(); commit(items[active]); return; }
          if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); return; }
        }
        onKeyDown?.(event);
      }} />
    {open && <div className="prompt-assist-suggestions" id={id} role="listbox" aria-label="素材候補">{items.length === 0 && <div role="status" className="prompt-assist-suggestion">登録済みの素材がありません。Library の「素材」から登録できます。</div>}{items.map((item, index) => <div key={item.componentId}>
      {(index === 0 || rank(items[index - 1]) !== rank(item)) && <div className="prompt-assist-suggestion-meta">{category(item)}</div>}<div id={`${id}-${index}`} role="option" aria-selected={index === active} className={index === active ? "prompt-assist-suggestion active" : "prompt-assist-suggestion"} onMouseDown={(event) => event.preventDefault()} onClick={() => commit(item)}>
      <span className="prompt-assist-suggestion-name"><MaterialThumbnail route={item.primaryAssetId ? thumbnailUrl(item.primaryAssetId) : undefined} fallbackRoute={item.primaryAssetId ? materialContentUrl(item.primaryAssetId) : undefined} loadAssetMedia={loadAssetMedia} /> {item.label} <small>@{item.handle}</small></span><span className="prompt-assist-suggestion-meta">{category(item)}</span>
    </div></div>)}</div>}
  </div></div>;
}
function rank(item: MaterialMention) { return item.materialCategory === "character" ? 0 : item.materialCategory === "style" ? 1 : 2; }
function category(item: MaterialMention) { return item.materialCategory === "outfit" ? "衣装" : ["キャラ", "画風", "その他"][rank(item)]; }
