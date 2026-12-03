import { useLocale } from "./i18n";
import { useEffect, useState, type CSSProperties, type ReactNode } from "react";

type Layout = { createWidth: number; historyWidth: number; createHidden: boolean; historyHidden: boolean; historyLeft: boolean };
const defaults: Layout = { createWidth: 360, historyWidth: 220, createHidden: false, historyHidden: false, historyLeft: false };
const key = "generation-studio:create-layout:v1";
function readLayout(): Layout {
  try {
    const value = JSON.parse(localStorage.getItem(key) ?? "null");
    if (!value || typeof value !== "object") return defaults;
    return { createWidth: Math.max(300, Math.min(480, Number(value.createWidth) || 360)), historyWidth: Math.max(160, Math.min(400, Number(value.historyWidth) || 220)), createHidden: value.createHidden === true, historyHidden: value.historyHidden === true, historyLeft: value.historyLeft === true };
  } catch { return defaults; }
}

export function useMobileCreate() {
  const [mobile, setMobile] = useState(() => typeof matchMedia !== "undefined" && matchMedia("(max-width: 720px)").matches);
  useEffect(() => {
    if (typeof matchMedia === "undefined") return;
    const query = matchMedia("(max-width: 720px)");
    const change = () => setMobile(query.matches);
    query.addEventListener("change", change); change();
    return () => query.removeEventListener("change", change);
  }, []);
  return mobile;
}

/** 配置の好みだけを保存し、CreationやURLの選択状態は保存しない。 */
export function CreateDock({ children, media, hasResult, onOpenStyleTuning }: { children: ReactNode; media: string; hasResult: boolean; onOpenStyleTuning?: () => void }) {
  const { t } = useLocale();
  const [layout, setLayout] = useState(readLayout);
  const [settings, setSettings] = useState(false);
  useEffect(() => { try { localStorage.setItem(key, JSON.stringify(layout)); } catch { /* 保存不可でも操作を継続 */ } }, [layout]);
  const style = { "--create-width": `${layout.createWidth}px`, "--history-width": `${layout.historyWidth}px` } as CSSProperties;
  return <div className="create-dock-root">
    <header className="create-dock-heading"><strong>{media === "image" ? t("ui.create", "Create") : t("ui.video", "Video")}</strong><span>{hasResult ? t("ui.preview", "Preview") : t("ui.new", "New creation")}</span>{media === "image" && <button type="button" className="text-button" onClick={() => window.dispatchEvent(new Event("studio:open-lora"))}>LoRA</button>}{media === "image" && onOpenStyleTuning && <button type="button" className="text-button" onClick={onOpenStyleTuning}>{t("ui.style", "Style tuning")}</button>}<button type="button" className="text-button dock-layout-toggle" aria-expanded={settings} onClick={() => setSettings(!settings)}>{t("ui.layout", "Layout")}</button></header>
    {settings && <div className="dock-layout-settings" aria-label={t("dock.columns", "Column layout")}>
      <label><input type="checkbox" checked={!layout.createHidden} onChange={e => setLayout({ ...layout, createHidden: !e.target.checked })} />{t("ui.create", "Create")}</label>
      <label>{t("dock.createWidth", "Create width")}<input type="range" aria-label={t("dock.createWidth", "Create width")} min="300" max="480" step="20" value={layout.createWidth} onChange={e => setLayout({ ...layout, createWidth: Number(e.target.value) })} /></label>
      <label><input type="checkbox" checked={!layout.historyHidden} onChange={e => setLayout({ ...layout, historyHidden: !e.target.checked })} />{t("ui.history", "History")}</label>
      <label>{t("dock.historyWidth", "History width")}<input type="range" aria-label={t("dock.historyWidth", "History width")} min="160" max="400" step="20" value={layout.historyWidth} onChange={e => setLayout({ ...layout, historyWidth: Number(e.target.value) })} /></label>
      <label><input type="checkbox" checked={layout.historyLeft} onChange={e => setLayout({ ...layout, historyLeft: e.target.checked })} />{t("dock.historyLeft", "Dock History left")}</label>
      <button type="button" className="text-button" onClick={() => setLayout(defaults)}>{t("dock.reset", "Reset layout")}</button>
    </div>}
    <div className="media-create-workspace create-dock" data-media={media} data-create-hidden={layout.createHidden} data-history-hidden={layout.historyHidden} data-history-left={layout.historyLeft} data-has-result={hasResult} style={style}>{children}</div>
  </div>;
}
