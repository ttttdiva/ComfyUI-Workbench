import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { Button, Checkbox, Input } from "../StudioPrimitives";
import type { ProtectedMediaLoader } from "../Gallery";

/** Imperative operations intentionally stop at the browser-owned mask bitmap. */
export interface ImageMaskEditorHandle {
  exportPNG(): Promise<File>;
  clear(): void;
}

export interface ImageMaskEditorProps {
  sourceURL?: string;
  sourceWidth: number;
  sourceHeight: number;
  initialMaskURL?: string;
  loadAssetMedia?: ProtectedMediaLoader;
  disabled?: boolean;
  onChange?: (dirty: boolean) => void;
  /** Optional future SAM/object-selection adapter. It returns mask image bytes only. */
  onAiSelectMask?: () => Promise<Blob | undefined>;
  /** Label for the optional AI / Auto Censor action. Defaults to "AI Select". */
  aiActionLabel?: string;
  /** Disable only the AI / Auto Censor action (Paint/Erase stay usable). */
  aiSelectDisabled?: boolean;
  /** Optional visual projection rendered in the same stage as source/mask. */
  overlay?: ReactNode;
}

type CanvasContext = CanvasRenderingContext2D;
type ResolvedMedia = { url: string; revoke: boolean };
type PointerPosition = { x: number; y: number };

const DEFAULT_BRUSH_SIZE = 32;
const MIN_BRUSH_SIZE = 4;
const MAX_BRUSH_SIZE = 256;
const HISTORY_LIMIT = 30;

function positiveDimension(value: number): number {
  return Number.isFinite(value) && value > 0 ? Math.max(1, Math.floor(value)) : 1;
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("Image could not be loaded."));
    image.src = url;
  });
}

function revokeResolvedMedia(media: ResolvedMedia | undefined, originalURL: string | undefined) {
  if (!media?.revoke || !media.url || media.url === originalURL) return;
  media.revoke = false;
  try { URL.revokeObjectURL(media.url); } catch { /* URL cleanup is best effort. */ }
}

function normalizeMask(context: CanvasContext, width: number, height: number) {
  if (typeof context.getImageData !== "function" || typeof context.putImageData !== "function") throw new Error("Mask canvas pixel access is unavailable.");
  try {
    const data = context.getImageData(0, 0, width, height);
    for (let index = 0; index < data.data.length; index += 4) {
      const gray = Math.round((data.data[index] + data.data[index + 1] + data.data[index + 2]) / 3);
      data.data[index] = gray;
      data.data[index + 1] = gray;
      data.data[index + 2] = gray;
      data.data[index + 3] = 255;
    }
    context.putImageData(data, 0, 0);
  } catch {
    throw new Error("Mask canvas pixels could not be normalized.");
  }
}

function paintSolid(context: CanvasContext, color: "#000" | "#fff", width: number, height: number) {
  context.save();
  context.globalCompositeOperation = "source-over";
  context.globalAlpha = 1;
  context.fillStyle = color;
  context.fillRect(0, 0, width, height);
  context.restore();
}


function transformMaskPixels(context: CanvasContext, width: number, height: number, mode: "invert" | "expand" | "shrink") {
  const image = context.getImageData(0, 0, width, height);
  if (mode === "invert") {
    for (let offset = 0; offset < image.data.length; offset += 4) {
      const value = 255 - image.data[offset];
      image.data[offset] = value;
      image.data[offset + 1] = value;
      image.data[offset + 2] = value;
      image.data[offset + 3] = 255;
    }
    context.putImageData(image, 0, 0);
    return;
  }

  const source = new Uint8ClampedArray(image.data);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      let value = mode === "expand" ? 0 : 255;
      for (let dy = -1; dy <= 1; dy += 1) {
        for (let dx = -1; dx <= 1; dx += 1) {
          const sx = Math.max(0, Math.min(width - 1, x + dx));
          const sy = Math.max(0, Math.min(height - 1, y + dy));
          const sample = source[(sy * width + sx) * 4] ?? 0;
          value = mode === "expand" ? Math.max(value, sample) : Math.min(value, sample);
        }
      }
      const offset = (y * width + x) * 4;
      image.data[offset] = value;
      image.data[offset + 1] = value;
      image.data[offset + 2] = value;
      image.data[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
}

function canvasToPNG(canvas: HTMLCanvasElement, isCurrent: () => boolean): Promise<File> {
  return new Promise((resolve, reject) => {
    if (!isCurrent()) {
      reject(new Error("Mask editor is no longer active."));
      return;
    }
    const fallback = () => {
      if (!isCurrent()) {
        reject(new Error("Mask editor is no longer active."));
        return;
      }
      try {
        const dataURL = canvas.toDataURL("image/png");
        const comma = dataURL.indexOf(",");
        if (comma < 0) throw new Error("Mask canvas could not be encoded.");
        const binary = atob(dataURL.slice(comma + 1));
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
        resolve(new File([bytes], "mask.png", { type: "image/png" }));
      } catch (error) {
        reject(error);
      }
    };
    if (typeof canvas.toBlob !== "function") {
      fallback();
      return;
    }
    try {
      canvas.toBlob((blob) => {
        // The async callback is a second fence: unmount/source changes while
        // the browser encodes must never return an old mask to an uploader.
        if (!isCurrent()) {
          reject(new Error("Mask editor is no longer active."));
        } else if (blob) {
          resolve(new File([blob], "mask.png", { type: "image/png" }));
        } else {
          fallback();
        }
      }, "image/png");
    } catch {
      fallback();
    }
  });
}

export function pointerPosition(event: { clientX: number; clientY: number }, canvas: HTMLCanvasElement, width: number, height: number): PointerPosition {
  const rect = canvas.getBoundingClientRect();
  const displayWidth = Math.max(1, rect.width || canvas.clientWidth || width);
  const displayHeight = Math.max(1, rect.height || canvas.clientHeight || height);
  // contain表示の余白は画像座標へ含めない。source/maskの同じ矩形を使う。
  const contain = getComputedStyle(canvas).objectFit === "contain";
  const scale = Math.min(displayWidth / width, displayHeight / height);
  const imageWidth = contain ? width * scale : displayWidth;
  const imageHeight = contain ? height * scale : displayHeight;
  const left = rect.left + (displayWidth - imageWidth) / 2;
  const top = rect.top + (displayHeight - imageHeight) / 2;
  return {
    x: Math.max(0, Math.min(width, (event.clientX - left) * width / imageWidth)),
    y: Math.max(0, Math.min(height, (event.clientY - top) * height / imageHeight)),
  };
}

function releasePointerCapture(canvas: HTMLCanvasElement, pointerId: number) {
  try {
    if (typeof canvas.hasPointerCapture !== "function" || canvas.hasPointerCapture(pointerId)) canvas.releasePointerCapture?.(pointerId);
  } catch {
    // jsdom and Safari can expose capture methods without a live capture.
  }
}

/**
 * Small, provider-neutral source/mask editor. The source is rendered into a
 * canvas so the mask and source always share exact dimensions; only the mask
 * canvas is mutable/exported.
 */
export const ImageMaskEditor = forwardRef<ImageMaskEditorHandle, ImageMaskEditorProps>(function ImageMaskEditor({ sourceURL, sourceWidth, sourceHeight, initialMaskURL, loadAssetMedia, disabled = false, onChange, onAiSelectMask, aiActionLabel = "AI Select", aiSelectDisabled = false, overlay }, ref) {
  const width = positiveDimension(sourceWidth);
  const height = positiveDimension(sourceHeight);
  const sourceCanvasRef = useRef<HTMLCanvasElement>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const epochRef = useRef(0);
  const mountedRef = useRef(true);
  const drawingRef = useRef(false);
  const pointerIdRef = useRef<number>();
  const lastPointerRef = useRef<PointerPosition>();
  const rectangleStartRef = useRef<PointerPosition>();
  const onChangeRef = useRef(onChange);
  const undoRef = useRef<ImageData[]>([]);
  const redoRef = useRef<ImageData[]>([]);
  const [undoCount, setUndoCount] = useState(0);
  const [redoCount, setRedoCount] = useState(0);
  const [mode, setMode] = useState<"paint" | "erase" | "rectangle">("paint");
  const [brushSize, setBrushSize] = useState(DEFAULT_BRUSH_SIZE);
  const [showOverlay, setShowOverlay] = useState(true);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const disabledRef = useRef(disabled);
  const loadingRef = useRef(loading);
  const failedRef = useRef(failed);

  onChangeRef.current = onChange;
  disabledRef.current = disabled;
  loadingRef.current = loading;
  failedRef.current = failed;

  const isCurrent = useCallback((epoch: number) => mountedRef.current && epochRef.current === epoch, []);

  const resetPointer = useCallback(() => {
    const canvas = maskCanvasRef.current;
    const pointerId = pointerIdRef.current;
    drawingRef.current = false;
    lastPointerRef.current = undefined;
    rectangleStartRef.current = undefined;
    pointerIdRef.current = undefined;
    if (canvas && pointerId !== undefined) releasePointerCapture(canvas, pointerId);
  }, []);


  const syncHistoryCounts = useCallback(() => {
    setUndoCount(undoRef.current.length);
    setRedoCount(redoRef.current.length);
  }, []);

  const clearHistory = useCallback(() => {
    undoRef.current = [];
    redoRef.current = [];
    syncHistoryCounts();
  }, [syncHistoryCounts]);

  const pushUndo = useCallback(() => {
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context || typeof context.getImageData !== "function") return false;
    try {
      undoRef.current.push(context.getImageData(0, 0, width, height));
      if (undoRef.current.length > HISTORY_LIMIT) undoRef.current.shift();
      redoRef.current = [];
      syncHistoryCounts();
      return true;
    } catch {
      return false;
    }
  }, [height, syncHistoryCounts, width]);

  const undoMask = useCallback(() => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    const previous = undoRef.current.pop();
    if (!canvas || !context || !previous) return;
    try {
      redoRef.current.push(context.getImageData(0, 0, width, height));
      if (redoRef.current.length > HISTORY_LIMIT) redoRef.current.shift();
      context.putImageData(previous, 0, 0);
      syncHistoryCounts();
      onChangeRef.current?.(true);
    } catch {
      setFailed(true);
    }
  }, [disabled, failed, height, loading, syncHistoryCounts, width]);

  const redoMask = useCallback(() => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    const next = redoRef.current.pop();
    if (!canvas || !context || !next) return;
    try {
      undoRef.current.push(context.getImageData(0, 0, width, height));
      if (undoRef.current.length > HISTORY_LIMIT) undoRef.current.shift();
      context.putImageData(next, 0, 0);
      syncHistoryCounts();
      onChangeRef.current?.(true);
    } catch {
      setFailed(true);
    }
  }, [disabled, failed, height, loading, syncHistoryCounts, width]);

  const clearMask = useCallback(() => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    pushUndo();
    paintSolid(context, "#000", width, height);
    try { normalizeMask(context, width, height); } catch { setFailed(true); return; }
    onChangeRef.current?.(true);
  }, [disabled, failed, height, loading, pushUndo, width]);


  const fillMask = useCallback(() => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    pushUndo();
    paintSolid(context, "#fff", width, height);
    try { normalizeMask(context, width, height); } catch { setFailed(true); return; }
    onChangeRef.current?.(true);
  }, [disabled, failed, height, loading, pushUndo, width]);

  const transformMask = useCallback((mode: "invert" | "expand" | "shrink") => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    pushUndo();
    try {
      transformMaskPixels(context, width, height, mode);
      normalizeMask(context, width, height);
      onChangeRef.current?.(true);
    } catch {
      setFailed(true);
    }
  }, [disabled, failed, height, loading, pushUndo, width]);

  const applyAiMask = useCallback(async () => {
    if (!onAiSelectMask || disabled || loading || failed || aiSelectDisabled) return;
    const epoch = epochRef.current;
    const blob = await onAiSelectMask();
    if (!blob || !isCurrent(epoch)) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const objectURL = URL.createObjectURL(blob);
    try {
      const image = await loadImage(objectURL);
      if (!isCurrent(epoch)) return;
      pushUndo();
      if (!isCurrent(epoch)) return;
      paintSolid(context, "#000", width, height);
      context.drawImage(image, 0, 0, width, height);
      normalizeMask(context, width, height);
      onChangeRef.current?.(true);
    } catch {
      if (isCurrent(epoch)) setFailed(true);
    } finally {
      URL.revokeObjectURL(objectURL);
    }
  }, [aiSelectDisabled, disabled, failed, height, isCurrent, loading, onAiSelectMask, pushUndo, width]);

  useImperativeHandle(ref, () => ({
    exportPNG: async () => {
      if (disabledRef.current || loadingRef.current || failedRef.current) throw new Error("Mask editor is not ready.");
      const canvas = maskCanvasRef.current;
      const epoch = epochRef.current;
      if (!canvas || !isCurrent(epoch)) throw new Error("Mask editor is not ready.");
      return canvasToPNG(canvas, () => isCurrent(epoch) && !disabledRef.current && !loadingRef.current && !failedRef.current);
    },
    clear: clearMask,
  }), [clearMask, isCurrent]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      epochRef.current += 1;
      resetPointer();
    };
  }, [resetPointer]);

  useEffect(() => {
    const sourceCanvas = sourceCanvasRef.current;
    const maskCanvas = maskCanvasRef.current;
    if (!sourceCanvas || !maskCanvas) return;
    sourceCanvas.width = width;
    sourceCanvas.height = height;
    maskCanvas.width = width;
    maskCanvas.height = height;
    resetPointer();
    const epoch = ++epochRef.current;
    let cancelled = false;
    let sourceMedia: ResolvedMedia | undefined;
    let maskMedia: ResolvedMedia | undefined;
    setLoading(true);
    setFailed(false);

    const resolveMedia = async (url: string | undefined): Promise<ResolvedMedia | undefined> => {
      if (!url || !loadAssetMedia) return url ? { url, revoke: false } : undefined;
      const blob = await loadAssetMedia(url);
      // Check immediately after protected media resolves, before allocating a
      // URL that a stale request would otherwise leak.
      if (cancelled || !isCurrent(epoch)) return undefined;
      const resolvedURL = URL.createObjectURL(blob);
      return { url: resolvedURL, revoke: true };
    };

    const draw = async () => {
      try {
        const sourceResolved = await resolveMedia(sourceURL);
        if (cancelled || !isCurrent(epoch)) return;
        sourceMedia = sourceResolved;
        const maskResolved = await resolveMedia(initialMaskURL);
        if (cancelled || !isCurrent(epoch)) return;
        maskMedia = maskResolved;

        const sourceContext = sourceCanvas.getContext("2d");
        const maskContext = maskCanvas.getContext("2d");
        if (!sourceContext || !maskContext) throw new Error("Mask editor canvas is unavailable.");
        sourceContext.clearRect(0, 0, width, height);
        paintSolid(maskContext, "#000", width, height);

        if (sourceResolved) {
          const image = await loadImage(sourceResolved.url);
          // Check after image decode and again immediately before draw.
          if (cancelled || !isCurrent(epoch)) return;
          if (cancelled || !isCurrent(epoch)) return;
          sourceContext.drawImage(image, 0, 0, width, height);
        }
        if (maskResolved) {
          const image = await loadImage(maskResolved.url);
          if (cancelled || !isCurrent(epoch)) return;
          if (cancelled || !isCurrent(epoch)) return;
          maskContext.drawImage(image, 0, 0, width, height);
          normalizeMask(maskContext, width, height);
        }
        if (cancelled || !isCurrent(epoch)) return;
        clearHistory();
        setLoading(false);
      } catch {
        if (cancelled || !isCurrent(epoch)) return;
        setFailed(true);
        setLoading(false);
      } finally {
        revokeResolvedMedia(sourceMedia, sourceURL);
        revokeResolvedMedia(maskMedia, initialMaskURL);
      }
    };
    void draw();
    return () => {
      cancelled = true;
      epochRef.current += 1;
      resetPointer();
      revokeResolvedMedia(sourceMedia, sourceURL);
      revokeResolvedMedia(maskMedia, initialMaskURL);
    };
  }, [clearHistory, height, initialMaskURL, isCurrent, loadAssetMedia, resetPointer, sourceURL, width]);

  const drawAtPointer = useCallback((event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (disabled || loading || failed) return;
    const canvas = maskCanvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const current = pointerPosition(event, canvas, width, height);
    const previous = lastPointerRef.current ?? current;
    context.save();
    context.globalCompositeOperation = "source-over";
    context.globalAlpha = 1;
    context.strokeStyle = mode === "paint" ? "#fff" : "#000";
    context.fillStyle = mode === "paint" ? "#fff" : "#000";
    context.lineWidth = Math.max(1, brushSize);
    context.lineCap = "round";
    context.lineJoin = "round";
    context.beginPath();
    context.moveTo(previous.x, previous.y);
    context.lineTo(current.x, current.y);
    context.stroke();
    context.beginPath();
    context.arc(current.x, current.y, Math.max(0.5, brushSize / 2), 0, Math.PI * 2);
    context.fill();
    context.restore();
    lastPointerRef.current = current;
    onChangeRef.current?.(true);
  }, [brushSize, disabled, failed, height, loading, mode, width]);

  const startDrawing = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (disabled || loading || failed || (event.button !== undefined && event.button !== 0)) return;
    if (drawingRef.current) return;
    if (mode !== "rectangle") pushUndo();
    drawingRef.current = true;
    pointerIdRef.current = event.pointerId;
    lastPointerRef.current = undefined;
    rectangleStartRef.current = mode === "rectangle" ? pointerPosition(event, event.currentTarget, width, height) : undefined;
    try { event.currentTarget.setPointerCapture?.(event.pointerId); } catch { /* optional browser API */ }
    if (mode !== "rectangle") drawAtPointer(event);
  };

  const continueDrawing = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (drawingRef.current && pointerIdRef.current === event.pointerId && mode !== "rectangle") drawAtPointer(event);
  };

  const stopDrawing = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || pointerIdRef.current !== event.pointerId) return;
    const start = rectangleStartRef.current;
    if (start && !disabled && !loading && !failed) {
      const end = pointerPosition(event, event.currentTarget, width, height);
      // A click or a drag along one axis is not a region, even at fractional coordinates.
      if (start.x !== end.x && start.y !== end.y) {
        const left = Math.floor(Math.min(start.x, end.x));
        const top = Math.floor(Math.min(start.y, end.y));
        const right = Math.ceil(Math.max(start.x, end.x));
        const bottom = Math.ceil(Math.max(start.y, end.y));
        const context = event.currentTarget.getContext("2d");
        if (context) {
          pushUndo();
          context.save();
          context.globalCompositeOperation = "source-over";
          context.globalAlpha = 1;
          context.fillStyle = "#fff";
          context.fillRect(left, top, right - left, bottom - top);
          context.restore();
          onChangeRef.current?.(true);
        }
      }
    }
    resetPointer();
  };

  const cancelDrawing = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    if (drawingRef.current && pointerIdRef.current === event.pointerId) resetPointer();
  };

  const keyboardMode = (event: ReactKeyboardEvent<HTMLCanvasElement>) => {
    if (event.key === "Escape") {
      resetPointer();
    } else if (event.key === "p" || event.key === "P") {
      event.preventDefault();
      resetPointer();
      setMode("paint");
    } else if (event.key === "e" || event.key === "E") {
      event.preventDefault();
      resetPointer();
      setMode("erase");
    } else if (event.key === "c" || event.key === "C") {
      event.preventDefault();
      clearMask();
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      if (event.shiftKey) redoMask(); else undoMask();
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
      event.preventDefault();
      redoMask();
    }
  };

  return (
    <div className="image-mask-editor" data-image-mask-editor data-ready={!loading && !failed}>
      <div className="image-mask-editor-stage">
        <canvas ref={sourceCanvasRef} className="image-mask-editor-source" aria-label="Source image" />
        {overlay && <div className="image-mask-editor-overlay">{overlay}</div>}
        <canvas
          ref={maskCanvasRef}
          className={`image-mask-editor-mask${showOverlay ? "" : " is-hidden"}`}
          aria-label="Image mask editor"
          tabIndex={disabled || loading || failed ? -1 : 0}
          onKeyDown={keyboardMode}
          onPointerDown={startDrawing}
          onPointerMove={continueDrawing}
          onPointerUp={stopDrawing}
          onPointerCancel={cancelDrawing}
          onLostPointerCapture={cancelDrawing}
        />
        {(loading || failed) && <div className="image-mask-editor-notice" role="status">{loading ? "Loading mask editor…" : "Mask editor unavailable"}</div>}
      </div>
      <div className="image-mask-editor-toolbar" aria-label="Mask controls">
        <div className="image-mask-editor-tool-row">
          <Button variant={mode === "paint" ? "primary" : "secondary"} aria-pressed={mode === "paint"} onClick={() => { resetPointer(); setMode("paint"); }} disabled={disabled || loading || failed}>Paint</Button>
          <Button variant={mode === "rectangle" ? "primary" : "secondary"} aria-pressed={mode === "rectangle"} onClick={() => { resetPointer(); setMode("rectangle"); }} disabled={disabled || loading || failed}>Rectangle</Button>
          <Button variant={mode === "erase" ? "primary" : "secondary"} aria-pressed={mode === "erase"} onClick={() => { resetPointer(); setMode("erase"); }} disabled={disabled || loading || failed}>Erase</Button>
          <Button variant="secondary" onClick={undoMask} disabled={disabled || loading || failed || undoCount === 0}>Undo</Button>
          <Button variant="secondary" onClick={redoMask} disabled={disabled || loading || failed || redoCount === 0}>Redo</Button>
          <Button variant="secondary" onClick={fillMask} disabled={disabled || loading || failed}>Fill All</Button>
          <Button variant="secondary" onClick={() => transformMask("invert")} disabled={disabled || loading || failed}>Invert</Button>
          <Button variant="secondary" onClick={() => transformMask("expand")} disabled={disabled || loading || failed}>Expand</Button>
          <Button variant="secondary" onClick={() => transformMask("shrink")} disabled={disabled || loading || failed}>Shrink</Button>
          {onAiSelectMask && <Button variant="secondary" onClick={() => void applyAiMask()} disabled={disabled || loading || failed || aiSelectDisabled}>{aiActionLabel}</Button>}
          <Button variant="secondary" onClick={clearMask} disabled={disabled || loading || failed}>Clear</Button>
        </div>
        <label className="image-mask-editor-brush-size">Brush size <Input aria-label="Brush size" type="range" min={MIN_BRUSH_SIZE} max={MAX_BRUSH_SIZE} step={2} value={brushSize} onChange={(event) => setBrushSize(Number(event.target.value))} disabled={disabled || loading || failed} /><output>{brushSize}px</output></label>
        <Checkbox label="Show mask overlay" checked={showOverlay} onChange={(event) => setShowOverlay(event.currentTarget.checked)} disabled={disabled || failed} />
      </div>
    </div>
  );
});

ImageMaskEditor.displayName = "ImageMaskEditor";

export default ImageMaskEditor;
