import { useLocale } from "./i18n";
export type ImageInspectorTab = "model" | "settings" | "inputs" | "advanced";
const tabs: readonly [ImageInspectorTab, string][] = [["model", "Prompt"], ["settings", "Settings"], ["inputs", "Prompt Tools"], ["advanced", "Presets"]];

/** タブは表示内容だけを切り替え、ページや別のスクロール領域を移動しない。 */
export function ImageInspectorTabs({ value, onChange }: { value: ImageInspectorTab; onChange: (value: ImageInspectorTab) => void }) {
  const { t } = useLocale();
  return <div className="media-first-inspector-tabs" role="tablist" aria-label="Generation Inspector">
    {tabs.map(([tab, label], index) => <button key={tab} id={`image-inspector-tab-${tab}`} type="button" role="tab" aria-selected={value === tab} aria-controls={`image-inspector-panel-${tab}`} tabIndex={value === tab ? 0 : -1} onClick={() => onChange(tab)} onKeyDown={event => {
      const next = event.key === "ArrowRight" ? (index + 1) % tabs.length : event.key === "ArrowLeft" ? (index + tabs.length - 1) % tabs.length : event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : undefined;
      if (next === undefined) return;
      event.preventDefault();
      onChange(tabs[next][0]);
      event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus({ preventScroll: true });
    }}>{t(({ model: "ui.prompt", settings: "ui.settings", inputs: "ui.promptTools", advanced: "ui.presets" } as const)[tab], label)}</button>)}
  </div>;
}
