import { useId, useRef, useState, type KeyboardEvent, type RefObject } from "react";
import type { ProtectedMediaLoader } from "./Gallery";
import { foldMaterialHandle, insertMaterialMention, materialThumbnailUrl, materialContentUrl, mentionFragment, retainMaterialBindings, type MaterialBinding } from "./MaterialMentionTextarea";
import { MaterialThumbnail } from "./MaterialThumbnail";
import type { MaterialMention } from "./api/variationProgramTypes";

export function useMaterialAutocomplete({ value, onChange, textareaRef, bindings, onBindingsChange, searchMentions, onMentionSelected, loadAssetMedia }: {
  value: string; onChange(value: string): void; textareaRef: RefObject<HTMLTextAreaElement | null>;
  bindings?: MaterialBinding[]; onBindingsChange?(bindings: MaterialBinding[]): void;
  searchMentions?(query: string): Promise<MaterialMention[]>; onMentionSelected?(item: MaterialMention): void;
  loadAssetMedia?: ProtectedMediaLoader;
}) {
  const [items, setItems] = useState<MaterialMention[]>([]);
  const [fragment, setFragment] = useState<ReturnType<typeof mentionFragment>>();
  const [active, setActive] = useState(0);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const request = useRef(0);
  const id = useId();
  const close = () => { request.current++; setItems([]); setFragment(undefined); };
  const refresh = (text: string, cursor: number, composing = false) => {
    // 内容が変わらないのに新しい配列を渡すと、親の binding 依存 effect が打鍵ごとに再実行される。
    const retained = retainMaterialBindings(text, bindings ?? []);
    if (retained.length !== (bindings ?? []).length) onBindingsChange?.(retained);
    const next = !composing && searchMentions ? mentionFragment(text, cursor) : undefined;
    if (!next) { close(); return; }
    setFragment(next);
    setItems([]); setLoading(true); setFailed(false);
    const ticket = ++request.current;
    void searchMentions!(next.query).then((result) => { if (request.current === ticket) { setItems(result.filter((item) => typeof item.handle === "string" && item.handle.trim().length > 0).sort((a, b) => rank(a) - rank(b))); setActive(0); setLoading(false); } }).catch(() => { if (request.current === ticket) { setItems([]); setFailed(true); setLoading(false); } });
  };
  const commit = (item: MaterialMention) => {
    if (!fragment) return;
    const edit = insertMaterialMention(value, fragment, item.handle);
    onChange(edit.value);
    onBindingsChange?.([...retainMaterialBindings(edit.value, bindings ?? []).filter((pin) => foldMaterialHandle(pin.handle) !== foldMaterialHandle(item.handle)), { handle: item.handle, component_id: item.componentId, component_revision_id: item.latestRevisionId, checksum: item.checksum }].slice(-8));
    onMentionSelected?.(item); close();
    requestAnimationFrame(() => { textareaRef.current?.focus(); textareaRef.current?.setSelectionRange(edit.cursor, edit.cursor); });
  };
  const open = Boolean(fragment && !loading);
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!open || event.nativeEvent.isComposing || event.keyCode === 229) return false;
    if (items.length && (event.key === "ArrowUp" || event.key === "ArrowDown")) { event.preventDefault(); setActive((i) => (i + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length); return true; }
    if (items.length && event.key === "Enter" && !event.shiftKey && !event.ctrlKey && !event.metaKey) { event.preventDefault(); commit(items[active]); return true; }
    if (event.key === "Escape") { event.preventDefault(); event.stopPropagation(); close(); return true; }
    return false;
  };
  const popup = open ? <div id={id} role="listbox" aria-label="素材候補" className="prompt-assist-suggestions">{items.length === 0 && <div role="status" className="prompt-assist-suggestion">{failed ? "素材候補を取得できませんでした。もう一度入力すると再試行します。" : "登録済みの素材がありません。Library の「素材」から登録できます。"}</div>}{items.map((item, index) => <div key={item.componentId}>{(index === 0 || rank(items[index - 1]) !== rank(item)) && <div className="prompt-assist-suggestion-meta">{category(item)}</div>}<div id={`${id}-${index}`} role="option" aria-selected={index === active} className={index === active ? "prompt-assist-suggestion active" : "prompt-assist-suggestion"} onMouseDown={(event) => event.preventDefault()} onClick={() => commit(item)}><span className="prompt-assist-suggestion-name"><MaterialThumbnail route={item.primaryAssetId ? materialThumbnailUrl(item.primaryAssetId) : undefined} fallbackRoute={item.primaryAssetId ? materialContentUrl(item.primaryAssetId) : undefined} loadAssetMedia={loadAssetMedia} /> {item.label} @{item.handle}</span><span className="prompt-assist-suggestion-meta">{category(item)}</span></div></div>)}</div> : null;
  return { refresh, close, onKeyDown, popup, open, id, active: items.length ? active : undefined };
}

function rank(item: MaterialMention) { return item.materialCategory === "character" ? 0 : item.materialCategory === "style" ? 1 : 2; }
function category(item: MaterialMention) { return item.materialCategory === "outfit" ? "衣装" : ["キャラ", "画風", "その他"][rank(item)]; }
