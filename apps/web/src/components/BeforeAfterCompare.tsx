import { useEffect, useState } from "react";
import type { ProtectedMediaLoader } from "../Gallery";

export interface BeforeAfterCompareProps {
  beforeUrl: string;
  afterUrl: string;
  beforeLabel?: string;
  afterLabel?: string;
  onClose?: () => void;
}

export type BeforeAfterMode = "split" | "toggle";

/**
 * Display-only Before/After comparison for two already-authorized image URLs
 * (blob: object URLs or same-origin protected media). Split mode clips the
 * After layer with a slider; Toggle mode shows one layer at a time. "Hold"
 * shows Before while pressed (pointer, touch, or Space/Enter), which keeps
 * the comparison usable on phones. Both layers share one aspect-fit box so
 * differing output sizes (upscale, crop) stay aligned.
 */
export function BeforeAfterCompare({ beforeUrl, afterUrl, beforeLabel = "Before", afterLabel = "After", onClose }: BeforeAfterCompareProps) {
  const [split, setSplit] = useState(50);
  const [mode, setMode] = useState<BeforeAfterMode>("split");
  const [showBefore, setShowBefore] = useState(false);
  const [holding, setHolding] = useState(false);
  const beforeOnly = holding || (mode === "toggle" && showBefore);
  const afterClip = beforeOnly ? "inset(0 0 0 100%)" : mode === "toggle" ? "none" : `inset(0 0 0 ${split}%)`;
  return <section className="before-after-compare" aria-label="Before / After comparison">
    <header>
      <div className="before-after-modes" role="group" aria-label="Compare mode">
        <button type="button" className="secondary-button tiny" aria-pressed={mode === "split"} onClick={() => setMode("split")}>Split</button>
        <button type="button" className="secondary-button tiny" aria-pressed={mode === "toggle"} onClick={() => setMode("toggle")}>Toggle</button>
      </div>
      {mode === "split" && <>
        <span>{beforeLabel}</span>
        <input
          type="range"
          min={0}
          max={100}
          value={split}
          aria-label="Before / After split"
          onChange={(event) => setSplit(Number(event.target.value))}
        />
        <span>{afterLabel}</span>
      </>}
      {mode === "toggle" && <button type="button" className="secondary-button tiny" aria-pressed={showBefore} onClick={() => setShowBefore((value) => !value)}>{showBefore ? `Showing ${beforeLabel}` : `Showing ${afterLabel}`}</button>}
      <button
        type="button"
        className="secondary-button tiny before-after-hold"
        aria-pressed={holding}
        onPointerDown={(event) => { event.currentTarget.setPointerCapture?.(event.pointerId); setHolding(true); }}
        onPointerUp={() => setHolding(false)}
        onPointerCancel={() => setHolding(false)}
        onPointerLeave={() => setHolding(false)}
        onKeyDown={(event) => { if (event.key === " " || event.key === "Enter") { event.preventDefault(); setHolding(true); } }}
        onKeyUp={(event) => { if (event.key === " " || event.key === "Enter") setHolding(false); }}
        onBlur={() => setHolding(false)}
      >Hold for {beforeLabel}</button>
      {onClose && <button type="button" className="secondary-button tiny" onClick={onClose}>Hide compare</button>}
    </header>
    <div className="before-after-stage" data-mode={mode} data-showing={beforeOnly ? "before" : "after"}>
      <img src={beforeUrl} alt={beforeLabel} />
      <img src={afterUrl} alt={afterLabel} style={{ clipPath: afterClip }} />
      {mode === "split" && !beforeOnly && <span className="before-after-divider" style={{ left: `${split}%` }} aria-hidden="true" />}
      <span className="before-after-badge" aria-live="polite">{beforeOnly ? beforeLabel : mode === "toggle" ? afterLabel : `${beforeLabel} | ${afterLabel}`}</span>
    </div>
  </section>;
}

/** Resolve a protected media route to a revocable object URL. */
export function useProtectedObjectUrl(contentUrl: string | undefined, loadAssetMedia?: ProtectedMediaLoader): string | undefined {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    if (!contentUrl) {
      setUrl(undefined);
      return undefined;
    }
    if (!loadAssetMedia || contentUrl.startsWith("blob:")) {
      setUrl(contentUrl);
      return undefined;
    }
    let active = true;
    let objectUrl: string | undefined;
    void loadAssetMedia(contentUrl).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setUrl(objectUrl);
    }).catch(() => {
      if (active) setUrl(undefined);
    });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [contentUrl, loadAssetMedia]);
  return url;
}
