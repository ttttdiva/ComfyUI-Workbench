import { useEffect, useRef, useState } from "react";
import { SelectMenu } from "./StudioPrimitives";
import { VIDEO_COMPONENT_ROLES, videoPromptToText } from "./api/videoPromptComponents";
import type { VideoComponentRequest, VideoComponentResult, VideoComponentRole } from "./api/videoPromptComponents";
import type { PromptComponent, VariationProgramApiClient } from "./api/variationProgramTypes";

interface Props {
  client: VariationProgramApiClient;
  context: Pick<VideoComponentRequest, "provider" | "workflow" | "family">;
  mode: "video" | "h3";
  currentPrompt?: string;
  onApplyText?: (text: string) => void;
  onAddShots?: (result: NonNullable<VideoComponentResult["h3_composer"]>) => void;
}

export function VideoComponentPicker({ client, context, mode, currentPrompt = "", onApplyText, onAddShots }: Props) {
  const [open, setOpen] = useState(false);
  const [role, setRole] = useState<VideoComponentRole>("situation");
  const [components, setComponents] = useState<PromptComponent[]>([]);
  const [loading, setLoading] = useState(false);
  const [selections, setSelections] = useState<VideoComponentRequest["selections"]>({});
  const [result, setResult] = useState<VideoComponentResult>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const requestVersion = useRef(0);
  useEffect(() => { requestVersion.current += 1; setResult(undefined); setConfirm(false); setBusy(false); }, [context.provider, context.workflow, context.family]);
  useEffect(() => {
    if (!open) return;
    let active = true;
    setLoading(true);
    void client.listComponents({ status: "active", includeRevisions: true }).then(items => { if (active) setComponents(items); }).catch(() => { if (active) setError("部品一覧を取得できませんでした。"); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [client, open]);
  const choices = components.filter(item => item.status === "active" && item.latestRevisionId && (role === "fragment" ? item.componentKind === "fragment" : item.componentKind === "selectable" && item.roleId === role));
  const selectedCount = Object.values(selections).reduce((count, ids) => count + (ids?.length ?? 0), 0);
  const preview = result ? videoPromptToText(result.prompt) : "";
  async function assemble() {
    if (!client.promptFromVideoComponents) { setError("部品からの組み立ては利用できません。"); return; }
    const version = ++requestVersion.current;
    setBusy(true); setError(""); setResult(undefined); setConfirm(false);
    try {
      const response = await client.promptFromVideoComponents({ selections, ...context });
      if (version !== requestVersion.current) return;
      if (mode === "h3" && !response.h3_composer) { setError("H3 Composer の draft を取得できませんでした。"); return; }
      setResult(response);
    } catch (cause) {
      if (version !== requestVersion.current) return;
      const status = (cause as { status?: number })?.status;
      setError(status === 404 ? "選択した部品が見つかりません。部品一覧を更新してください。" : status === 422 ? "選択した部品の内容が正しくありません。" : "部品からの組み立てに失敗しました。");
    } finally { if (version === requestVersion.current) setBusy(false); }
  }
  return <section aria-label={mode === "h3" ? "部品から Shot を追加" : "部品から組み立て"}>
    <button type="button" className="secondary-button" aria-expanded={open} onClick={() => setOpen(!open)}>{mode === "h3" ? "部品から Shot を追加" : "部品から組み立て"}</button>
    {open && <div>
      <label>役割<SelectMenu ariaLabel="部品の役割" value={role} onValueChange={value => setRole(value as VideoComponentRole)} options={VIDEO_COMPONENT_ROLES.map(value => ({ value, label: value }))} /></label>
      <fieldset><legend>{role} の部品</legend>{loading ? <p className="form-hint" role="status">部品を読み込み中…</p> : choices.length === 0 && <p className="form-hint">選択できる部品はありません。</p>}{choices.map(item => { const id = item.latestRevisionId!; return <label key={id}><input type="checkbox" checked={(selections[role] ?? []).includes(id)} onChange={event => { requestVersion.current += 1; setBusy(false); setSelections(current => ({ ...current, [role]: event.target.checked ? [...(current[role] ?? []), id] : (current[role] ?? []).filter(value => value !== id) })); setResult(undefined); setConfirm(false); }} /> {item.latestRevision?.label ?? item.namespacePath}</label>; })}</fieldset>
      <button type="button" className="secondary-button" disabled={!selectedCount || busy} onClick={() => void assemble()}>{busy ? "組み立て中…" : "プレビュー"}</button>
      {error && <p className="form-error" role="alert">{error}</p>}
      {result && <div><small className="form-hint">Profile: {result.provenance.profile_id}</small>
        {mode === "video" ? <><label>組み立て結果<textarea className="studio-textarea" aria-label="組み立て結果" readOnly value={preview} rows={5} /></label><button type="button" className="secondary-button" disabled={!preview} onClick={() => { if (currentPrompt.trim()) setConfirm(true); else onApplyText?.(preview); }}>反映</button>{confirm && <div role="group" aria-label="既存プロンプトの確認"><p>既存のプロンプトがあります。</p><button type="button" className="secondary-button" onClick={() => { onApplyText?.(preview); setConfirm(false); }}>置換</button><button type="button" className="secondary-button" onClick={() => { onApplyText?.(`${currentPrompt}\n${preview}`); setConfirm(false); }}>末尾に追加</button><button type="button" className="secondary-button" onClick={() => setConfirm(false)}>取消</button></div>}</> : result.h3_composer && <><button type="button" className="secondary-button" disabled={!result.h3_composer.draft.shots.length} onClick={() => { onAddShots?.(result.h3_composer!); }}>Shot を追加</button>{Object.keys(result.h3_composer.unmapped_fields).length > 0 && <div><p>Shot に取り込まれない項目</p><ul>{Object.entries(result.h3_composer.unmapped_fields).map(([key, value]) => <li key={key}><strong>{key}</strong>: {Array.isArray(value) ? value.join("; ") : value}</li>)}</ul>{result.h3_composer.unmapped_fields.camera_preset && <p className="form-hint">追加した Shot の camera preset を確認してください。</p>}</div>}</>}
      </div>}
    </div>}
  </section>;
}
