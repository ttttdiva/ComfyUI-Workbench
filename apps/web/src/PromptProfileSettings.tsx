import { useEffect, useState } from "react";
import { Checkbox } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";

export function PromptProfileSettings({ apiClient, scopeKey, onEnabledChange }: { apiClient: VariationProgramApiClient; scopeKey?: string; onEnabledChange?: (enabled: boolean) => void }) {
  const [enabled, setEnabled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [reload, setReload] = useState(0);
  useEffect(() => {
    let active = true;
    setLoaded(false); setError("");
    if (!apiClient.getProjectSettings) return () => { active = false; };
    void apiClient.getProjectSettings().then(value => {
      if (active) { setEnabled(value.promptProfileRulesEnabled); setLoaded(true); }
    }).catch(() => { if (active) setError("プロンプト規則の設定を読み込めませんでした。"); });
    return () => { active = false; };
  }, [apiClient, scopeKey, reload]);
  useEffect(() => {
    onEnabledChange?.(loaded && enabled);
    return () => onEnabledChange?.(false);
  }, [enabled, loaded, onEnabledChange]);
  if (!apiClient.getProjectSettings || !apiClient.putProjectSettings) return null;
  const save = async (next: boolean) => {
    const previous = enabled;
    setEnabled(next); setBusy(true); setError("");
    try { const result = await apiClient.putProjectSettings!(next); setEnabled(result.promptProfileRulesEnabled); }
    catch { setEnabled(previous); setError("プロンプト規則の設定を保存できませんでした。"); }
    finally { setBusy(false); }
  };
  return <div className="image-workbench-section-body">
    <Checkbox label="モデル系統別のプロンプト規則を適用" checked={enabled} disabled={!loaded || busy} onChange={event => void save(event.target.checked)} />
    <InlineHelp label="モデル系統別のプロンプト規則"><p>ON時はSDXL、Anima、NovelAI、Flux等の記法規則を適用します。OFF時は従来どおりです。</p></InlineHelp>
    {error && <p className="form-error" role="alert">{error}{!loaded && <button type="button" className="text-button" onClick={() => setReload(value => value + 1)}>再読込</button>}</p>}
  </div>;
}
