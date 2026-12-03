import { useRef, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { handleTablistKeydown } from "./studioKeyboardShortcuts";

export type VideoWorkbenchMode = "general" | "single" | "production" | "previs";

/** 同じVideo workspace内の表示切替。生成契約は各既存workspaceが所有する。 */
export function VideoModeNavigation({ value, onChange, productionAvailable, generalAvailable = true, previsAvailable = false }: {
  value: VideoWorkbenchMode;
  onChange: (mode: VideoWorkbenchMode) => void;
  productionAvailable?: boolean;
  generalAvailable?: boolean;
  previsAvailable?: boolean;
}) {
  const pendingFocusFrameRef = useRef<number>();
  const ensureFocusedTabVisible = (target: HTMLElement) => {
    const navigation = target.closest<HTMLElement>(".video-workbench-navigation");
    if (!navigation || !navigation.contains(target) || target.getAttribute("role") !== "tab") return;
    const navigationRect = navigation.getBoundingClientRect();
    const targetRect = target.getBoundingClientRect();
    if (targetRect.left < navigationRect.left) navigation.scrollLeft -= navigationRect.left - targetRect.left;
    else if (targetRect.right > navigationRect.right) navigation.scrollLeft += targetRect.right - navigationRect.right;
  };
  const restoreKeyboardFocus = (target: HTMLElement, originalTarget: HTMLElement, attempt = 0) => {
    const ownerDocument = target.ownerDocument;
    const replacement = ownerDocument.getElementById(target.id);
    // React may still be committing the mode change when the first frame
    // fires. Wait until the replacement node replaces the old keyed tab.
    if (!(replacement instanceof HTMLElement) || (replacement === target && target.isConnected)) {
      if (attempt < 2) pendingFocusFrameRef.current = window.requestAnimationFrame(() => restoreKeyboardFocus(target, originalTarget, attempt + 1));
      else pendingFocusFrameRef.current = undefined;
      return;
    }
    pendingFocusFrameRef.current = undefined;
    if (replacement.getAttribute("aria-selected") !== "true") return;
    const active = ownerDocument.activeElement;
    // A remount normally leaves focus on body. If the user moved focus to a
    // different control before the replacement appeared, leave that choice
    // alone rather than stealing focus back to the old tab.
    const remountPreservedOriginalFocus = active instanceof HTMLElement && active.id === originalTarget.id && !originalTarget.isConnected;
    if (active !== ownerDocument.body && active !== ownerDocument.documentElement && active !== originalTarget && active !== target && !remountPreservedOriginalFocus) return;
    replacement.focus();
    ensureFocusedTabVisible(replacement);
  };
  const handleNavigationKeyDown = (event: ReactKeyboardEvent<HTMLElement>) => {
    const originalTarget = event.target;
    if (!(originalTarget instanceof HTMLElement) || originalTarget.getAttribute("role") !== "tab" || originalTarget.ownerDocument.activeElement !== originalTarget) return;
    const target = handleTablistKeydown(event.nativeEvent);
    if (!target?.id) return;
    if (pendingFocusFrameRef.current !== undefined) window.cancelAnimationFrame(pendingFocusFrameRef.current);
    pendingFocusFrameRef.current = window.requestAnimationFrame(() => restoreKeyboardFocus(target, originalTarget));
  };
  return <nav className="video-workbench-navigation" role="tablist" aria-label="Video assistant modes" onKeyDown={handleNavigationKeyDown} onFocusCapture={event => { if (event.target instanceof HTMLElement) ensureFocusedTabVisible(event.target); }}>
    {generalAvailable && <button id="video-tab-general" type="button" role="tab" aria-label="General Video" aria-selected={value === "general"} aria-controls="video-panel-general" onClick={() => onChange("general")}>General</button>}
    {previsAvailable && <button id="video-tab-previs" type="button" role="tab" aria-label="プレビズからアニメ化" aria-selected={value === "previs"} aria-controls="video-panel-previs" onClick={() => onChange("previs")}>プレビズからアニメ化</button>}
    <button id="video-tab-h3" type="button" role="tab" aria-label="MiniMax H3" aria-selected={value === "single"} aria-controls="video-panel-h3" onClick={() => onChange("single")}>H3 Single</button>
    {productionAvailable && <button id="video-tab-production" type="button" role="tab" aria-label="Production / Context Loop" aria-selected={value === "production"} aria-controls="video-panel-h3" onClick={() => onChange("production")}>Production</button>}
  </nav>;
}
