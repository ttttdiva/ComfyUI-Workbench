import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { CatalogCharacter, CatalogWork, CharacterCatalogApiClient } from "./api/characterCatalogClient";
import type { PromptComponent } from "./api/variationProgramTypes";
import { Dialog, Input, SelectMenu } from "./StudioPrimitives";
import { usePresentationBack } from "./usePresentationBack";
import { CharacterCatalogImport } from "./CharacterCatalogImport";
import "./CharacterCatalogPicker.css";

const PAGE_SIZE = 50;
export interface CharacterCatalogPickerProps {
  apiClient: CharacterCatalogApiClient;
  slotIndex: number;
  projectId: string;
  selectionBlockedReason?: string;
  onSelect: (component: PromptComponent, slotIndex: number) => void;
  onClose: () => void;
}

/** 選択先は開いた時点のslot。閉じた後の遅い応答は生成draftへ渡さない。 */
export function CharacterCatalogPicker({ apiClient, slotIndex, projectId, selectionBlockedReason, onSelect, onClose }: CharacterCatalogPickerProps) {
  const [query, setQuery] = useState("");
  const [workId, setWorkId] = useState("");
  const [favoriteOnly, setFavoriteOnly] = useState(false);
  const [offset, setOffset] = useState(0);
  const [works, setWorks] = useState<CatalogWork[]>([]);
  const [characters, setCharacters] = useState<CatalogCharacter[]>([]);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string>();
  const [actionError, setActionError] = useState<string>();
  const [attempt, setAttempt] = useState(0);
  const [busy, setBusy] = useState<string>();
  const [membership, setMembership] = useState<Record<string, string>>({});
  const [importOpen, setImportOpen] = useState(false);
  const [notice, setNotice] = useState<string>();
  const context = useRef({ apiClient, slotIndex, projectId });
  context.current = { apiClient, slotIndex, projectId };
  const alive = useRef(true);
  const pending = useRef(false);
  const selectionKeys = useRef(new Map<string, string>());
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);
  const close = () => { alive.current = false; onClose(); };
  usePresentationBack(true, close);

  useEffect(() => {
    const controller = new AbortController();
    let current = true;
    setLoading(true); setLoadError(undefined); setCharacters([]);
    void Promise.all([
      apiClient.listWorks({ signal: controller.signal }),
      apiClient.listCharacters({ query: query.trim(), workId: workId || undefined, favorite: favoriteOnly ? true : undefined, limit: PAGE_SIZE, offset, signal: controller.signal }),
    ]).then(([nextWorks, page]) => {
      if (!current || !alive.current) return;
      setWorks(nextWorks);
      if (offset > 0 && offset >= page.total) { setOffset(Math.max(0, Math.floor((page.total - 1) / PAGE_SIZE) * PAGE_SIZE)); return; }
      setCharacters(page.items); setTotal(page.total);
    }).catch((error: unknown) => {
      if (current && alive.current) setLoadError(error instanceof Error ? error.message : "一覧を読み込めませんでした。");
    }).finally(() => { if (current && alive.current) setLoading(false); });
    return () => { current = false; controller.abort(); };
  }, [apiClient, query, workId, favoriteOnly, offset, attempt]);

  const select = async (character: CatalogCharacter, selectedWorkId: string) => {
    if (selectionBlockedReason || pending.current || !alive.current || !character.works.some(work => work.workId === selectedWorkId)) return;
    pending.current = true; setBusy(character.characterId); setActionError(undefined);
    const key = `${character.characterId}:${selectedWorkId}`;
    let idempotencyKey = selectionKeys.current.get(key);
    if (!idempotencyKey) { idempotencyKey = crypto.randomUUID(); selectionKeys.current.set(key, idempotencyKey); }
    try {
      const component = await apiClient.componentize(character.characterId, selectedWorkId, idempotencyKey, projectId);
      if (!alive.current || context.current.apiClient !== apiClient || context.current.slotIndex !== slotIndex || context.current.projectId !== projectId) return;
      onSelect(component, slotIndex);
      close();
    } catch (error: unknown) {
      if (alive.current) setActionError(error instanceof Error ? error.message : "キャラクターを選択できませんでした。");
    } finally {
      pending.current = false;
      if (alive.current) setBusy(undefined);
    }
  };
  const favorite = async (character: CatalogCharacter) => {
    if (pending.current || !alive.current) return;
    pending.current = true; setBusy(character.characterId); setActionError(undefined);
    try {
      await apiClient.setFavorite(character.characterId, !character.favorite);
      if (alive.current) setAttempt(value => value + 1);
    } catch (error: unknown) {
      if (alive.current) setActionError(error instanceof Error ? error.message : "お気に入りを更新できませんでした。");
    } finally { pending.current = false; if (alive.current) setBusy(undefined); }
  };

  return createPortal(<Dialog title={`キャラクターを選ぶ · Character ${slotIndex + 1}`} onClose={close} className="character-catalog-dialog">
    <p className="form-hint">選択したキャラクターをこのスロットへ適用します。衣装・ポーズ・背景は個別に設定できます。</p>
    <div className="character-catalog-toolbar">
      <Input type="search" maxLength={160} aria-label="キャラクター名・日本語名・タグを検索" placeholder="名前・日本語名・タグで検索" value={query} onChange={event => { setQuery(event.target.value); setOffset(0); }} />
      <SelectMenu ariaLabel="作品で絞り込む" value={workId || "all"} onValueChange={value => { setWorkId(value === "all" ? "" : value); setOffset(0); }} options={[{ value: "all", label: "すべての作品" }, ...works.map(work => ({ value: work.workId, label: work.name }))]} />
      <button type="button" className="secondary-button" aria-pressed={favoriteOnly} onClick={() => { setFavoriteOnly(value => !value); setOffset(0); }}>★ お気に入り</button>
      <button type="button" className="secondary-button" onClick={() => setImportOpen(value => !value)} aria-expanded={importOpen}>候補JSONを取り込む</button>
    </div>
    {importOpen && <CharacterCatalogImport apiClient={apiClient} onImported={result => { setNotice(`保存しました: 作品 ${result.imported_works} 件、キャラクター ${result.imported_characters} 件、更新 ${result.updated_characters} 件。`); setOffset(0); setAttempt(value => value + 1); }} />}
    {notice && <p role="status" className="form-hint">{notice}</p>}
    {selectionBlockedReason && <p role="alert" className="form-error">{selectionBlockedReason}</p>}
    {actionError && <p role="alert" className="form-error">{actionError}</p>}
    {loading && <p role="status">キャラクターを読み込み中…</p>}
    {loadError && <p role="alert" className="form-error">{loadError} <button type="button" className="secondary-button" onClick={() => setAttempt(value => value + 1)}>再試行</button></p>}
    {!loading && !loadError && <>
      <p className="form-hint">{total ? `${offset + 1}–${Math.min(offset + characters.length, total)} / ${total} 件` : "一致するキャラクターはありません。候補JSONの取り込み、または検索条件の変更をお試しください。"}</p>
      <div className="character-catalog-list">
        {characters.map(character => {
          const selectedWorkId = workId && character.works.some(work => work.workId === workId) ? workId : membership[character.characterId] ?? (character.works.length === 1 ? character.works[0].workId : "");
          const visibleJaAliases = character.jaAliases.filter(alias => alias !== character.name);
          return <article className="character-catalog-row" key={character.characterId}>
            <div className="character-catalog-description"><strong>{character.name}</strong><span className="character-catalog-tag">{character.canonicalTag}</span>{visibleJaAliases.length > 0 && <span>{visibleJaAliases.join(" / ")}</span>}<small>Danbooru投稿数: {character.postCount === null ? "未取得" : character.postCount.toLocaleString()} · 再現性の保証ではありません</small></div>
            <div className="character-catalog-actions">
              {character.works.length > 1 ? <SelectMenu ariaLabel={`${character.name}の所属作品`} value={selectedWorkId || "choose"} onValueChange={value => setMembership(current => ({ ...current, [character.characterId]: value === "choose" ? "" : value }))} options={[{ value: "choose", label: "作品を選択" }, ...character.works.map(work => ({ value: work.workId, label: work.name }))]} /> : <span>{character.works[0]?.name ?? "所属作品なし"}</span>}
              <button type="button" className="secondary-button" aria-label={`${character.name}のお気に入り`} aria-pressed={character.favorite} disabled={Boolean(busy)} onClick={() => void favorite(character)}>{character.favorite ? "★" : "☆"}</button>
              <button type="button" className="primary-button" disabled={Boolean(busy) || Boolean(selectionBlockedReason) || !selectedWorkId} onClick={() => void select(character, selectedWorkId)} aria-label={`${character.name}をCharacter ${slotIndex + 1}に選択`}>{busy === character.characterId ? "処理中…" : "選択"}</button>
            </div>
          </article>;
        })}
      </div>
      {total > PAGE_SIZE && <div className="character-catalog-pagination"><button type="button" className="secondary-button" disabled={offset === 0 || Boolean(busy)} onClick={() => setOffset(value => Math.max(0, value - PAGE_SIZE))}>前へ</button><button type="button" className="secondary-button" disabled={offset + PAGE_SIZE >= total || Boolean(busy)} onClick={() => setOffset(value => value + PAGE_SIZE)}>次へ</button></div>}
    </>}
  </Dialog>, document.body);
}
