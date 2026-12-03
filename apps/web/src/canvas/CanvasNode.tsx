import { StudioIcon } from "../StudioIcon";
import { useEffect, useRef, useState } from "react";
import type { CSSProperties, KeyboardEvent as ReactKeyboardEvent, MouseEvent as ReactMouseEvent } from "react";
import { Handle, NodeResizer, Position, useViewport, type NodeProps } from "@xyflow/react";
import type { CanvasAction, CanvasNode as CanvasNodeModel, CanvasSourceBinding } from "../api/canvasTypes";
import { scopedMediaRoute, useProtectedMedia } from "../Gallery";
import type { CanvasFlowNode } from "./canvasProjection";

function selectFromPointer(event: ReactMouseEvent<HTMLElement>, nodeId: string, onSelect: CanvasFlowNode["data"]["onSelect"]): void {
  // Media controls and resize affordances own their pointer events.  The
  // article remains the keyboard/pointer selection boundary for the node.
  const target = event.target;
  if (target instanceof Element && target.closest("button, input, textarea, select, audio, video")) return;
  onSelect?.(nodeId, { toggle: event.ctrlKey || event.metaKey });
}

function selectFromKeyboard(event: ReactKeyboardEvent<HTMLElement>, nodeId: string, onSelect: CanvasFlowNode["data"]["onSelect"]): void {
  if (event.key !== "Enter" && event.key !== " ") return;
  const target = event.target;
  if (target instanceof Element && target.closest("button, input, textarea, select, audio, video")) return;
  event.preventDefault();
  onSelect?.(nodeId, { toggle: event.ctrlKey || event.metaKey });
}

function SelectionButton({ node, selected, onSelect }: { node: CanvasNodeModel; selected: boolean; onSelect: CanvasFlowNode["data"]["onSelect"] }) {
  const { zoom } = useViewport();
  // React Flow scales the entire node tree with the canvas viewport. Keep the
  // semantic selection target at 44 CSS pixels on screen even when the user
  // fits a large canvas down to a smaller zoom level.
  const controlSize = Math.max(44, 44 / Math.max(zoom, 0.1));
  return <button type="button" style={{ minWidth: controlSize, minHeight: controlSize }} className="canvas-node-select-button nodrag nopan" aria-label={`${selected ? "Deselect" : "Select"} ${node.title}`} aria-pressed={selected} onClick={(event) => { event.stopPropagation(); onSelect?.(node.nodeId, { toggle: selected || event.ctrlKey || event.metaKey }); }}>
    <span aria-hidden="true">{selected ? "✓" : "○"}</span>
  </button>;
}

const statusLabels: Record<CanvasNodeModel["status"], string> = {
  draft: "Draft",
  ready: "Ready",
  queued: "Queued",
  running: "Running",
  review: "Review",
  accepted: "Accepted",
  stale: "Stale",
  failed: "Needs attention",
  blocked: "Blocked",
};

const PRIMARY_MIN_WIDTH = 220;
const PRIMARY_MIN_HEIGHT = 160;
const PRIMARY_MAX_WIDTH = 720;
const PRIMARY_MAX_HEIGHT = 560;

function previewBinding(node: CanvasNodeModel): { binding?: CanvasSourceBinding; state: "current" | "candidate" | "none" } {
  if (node.currentOutput) return { binding: node.currentOutput, state: "current" };
  const candidate = node.candidates?.[0];
  return candidate ? { binding: candidate, state: "candidate" } : { state: "none" };
}

function candidateCanBeAdopted(binding: CanvasSourceBinding | undefined): boolean {
  if (!binding || !/^[0-9a-f]{64}$/.test(binding.sourceChecksum ?? "")) return false;
  const canonicalId = /^[a-z][a-z0-9]{1,15}_[A-Za-z0-9_-]{8,160}$/;
  if (binding.sourceType === "asset") return canonicalId.test(binding.assetId ?? binding.sourceId) && (binding.assetId ?? binding.sourceId).startsWith("ast_");
  if (binding.sourceType === "output_version") return canonicalId.test(binding.outputVersionId ?? binding.sourceId) && (binding.outputVersionId ?? binding.sourceId).startsWith("outv_");
  return false;
}

function kindLabel(kind: CanvasNodeModel["kind"]): string { return kind.replace(/_/g, " "); }

function useLazyProtectedMedia(route: string | undefined, loadAssetMedia: CanvasFlowNode["data"]["loadAssetMedia"], enabled = true, eager = false) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [nearViewport, setNearViewport] = useState(() => typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (eager || nearViewport || typeof IntersectionObserver === "undefined") return;
    const node = containerRef.current;
    if (!node) return;
    const observer = new IntersectionObserver((entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return;
      setNearViewport(true);
      observer.disconnect();
    }, { rootMargin: "240px" });
    observer.observe(node);
    return () => observer.disconnect();
  }, [eager, nearViewport]);
  const ready = eager || nearViewport;
  return { containerRef, ready, media: useProtectedMedia(ready && enabled ? route : undefined, loadAssetMedia) };
}

function CanvasTileMedia({ node, binding, loadAssetMedia, compact = false }: { node: CanvasNodeModel; binding: CanvasSourceBinding; loadAssetMedia: CanvasFlowNode["data"]["loadAssetMedia"]; compact?: boolean }) {
  const { zoom } = useViewport();
  const thumbnail = scopedMediaRoute(binding.thumbnailUrl ?? undefined);
  const preview = scopedMediaRoute(binding.previewUrl ?? undefined);
  const video = node.kind === "video" || binding.mimeType?.startsWith("video/") === true;
  const audio = node.kind === "audio" || binding.mimeType?.startsWith("audio/") === true;
  const fullMedia = video || audio;
  const [fullMediaRequested, setFullMediaRequested] = useState(false);
  const route = video || audio ? (preview ?? thumbnail) : (thumbnail ?? preview);
  const lazy = useLazyProtectedMedia(route, loadAssetMedia, !fullMedia || fullMediaRequested, fullMediaRequested);
  const media = lazy.media;
  const label = binding.label ?? `${node.title} preview`;
  // Size controls in flow pixels so the parent React Flow zoom never shrinks
  // the actual hit target below the 44px accessibility minimum.
  const controlSize = Math.max(44, 44 / Math.max(zoom, 0.1));
  const mediaControlStyle = { minWidth: controlSize, minHeight: controlSize };
  const requestFullMedia = (event: { stopPropagation: () => void; target: EventTarget | null }) => {
    if (!fullMedia || !(event.target instanceof Element) || !event.target.closest("button")) return;
    event.stopPropagation();
    if (!fullMediaRequested) setFullMediaRequested(true);
  };
  let content;
  const fallbackClass = `canvas-primary-media-fallback ${compact ? "compact" : ""}`.trim();
  if (!route) content = <div className={fallbackClass} role="img" aria-label={`${label} unavailable`}>Preview unavailable</div>;
  else if (!loadAssetMedia) content = <div className={fallbackClass} role="img" aria-label={`${label} protected`}>Protected preview</div>;
  else if (fullMedia && !fullMediaRequested) content = <div className={fallbackClass} role="group" aria-label={`${label} preview ready`}>{!compact && <span>{video ? "Video" : "Audio"} preview</span>}<button type="button" style={mediaControlStyle} className="secondary-button tiny nodrag nopan" aria-label={`Load ${label} preview`} onPointerDown={requestFullMedia} onClick={requestFullMedia}>{compact ? "Load preview" : `Load ${label} preview`}</button></div>;
  else if (!lazy.ready) content = <div className={fallbackClass} role="status">Preview queued…</div>;
  else if (media.loading) content = <div className={fallbackClass} role="status">Loading preview…</div>;
  else if (media.error || !media.url) content = <div className={fallbackClass} role="alert">{!compact && <span>Preview unavailable</span>}<button type="button" style={mediaControlStyle} className="secondary-button tiny nodrag nopan" onClick={(event) => { event.stopPropagation(); media.retry(); }}>{compact ? "Retry" : "Retry preview"}</button></div>;
  else if (video && preview) content = <video className="canvas-primary-media-element nodrag nopan" src={media.url} controls preload="metadata" aria-label={label} onClick={(event) => event.stopPropagation()} />;
  else if (audio && preview) content = <div className={`canvas-primary-audio ${compact ? "compact" : ""}`}><span>{label}</span><audio className="nodrag nopan" src={media.url} controls preload="none" aria-label={label} onClick={(event) => event.stopPropagation()} /></div>;
  else content = <img className="canvas-primary-media-element" src={media.url} alt={label} loading="lazy" decoding="async" draggable={false} />;
  return <div ref={lazy.containerRef} className={`canvas-primary-media-content ${compact ? "compact" : ""}`} onClick={requestFullMedia}>{content}</div>;
}

function PrimaryCanvasTile({ data, selected, width, height, positionAbsoluteX, positionAbsoluteY }: NodeProps<CanvasFlowNode>) {
  const { zoom } = useViewport();
  const controlSize = Math.max(44, 44 / Math.max(zoom, 0.1));
  const node = data.canvasNode;
  const preview = previewBinding(node);
  const stale = node.status === "stale" || Boolean(node.staleInputs?.length);
  const staleReason = node.staleInputs?.find((input) => input.reason)?.reason ?? "An upstream source changed.";
  const hasMedia = Boolean(preview.binding && (preview.binding.thumbnailUrl || preview.binding.previewUrl));
  const candidate = preview.state === "candidate" ? preview.binding : undefined;
  const candidateAdoptable = candidateCanBeAdopted(candidate);
  const adoptCandidate = (event: ReactMouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    if (!candidate || !candidateAdoptable) return;
    const candidateAction: CanvasAction = { actionType: "adopt_output", nodeId: node.nodeId, payload: { candidateId: candidate.bindingId } };
    data.onAction?.(candidateAction);
  };
  const resizeWithKeyboard = (factor: number) => {
    const currentWidth = width ?? PRIMARY_MIN_WIDTH;
    const currentHeight = height ?? PRIMARY_MIN_HEIGHT;
    const minimumFactor = Math.max(PRIMARY_MIN_WIDTH / currentWidth, PRIMARY_MIN_HEIGHT / currentHeight);
    const maximumFactor = Math.min(PRIMARY_MAX_WIDTH / currentWidth, PRIMARY_MAX_HEIGHT / currentHeight);
    const boundedFactor = Math.min(maximumFactor, Math.max(minimumFactor, factor));
    const nextWidth = Math.round(currentWidth * boundedFactor);
    const nextHeight = Math.round(currentHeight * boundedFactor);
    data.onResizeEnd?.(node.nodeId, { x: positionAbsoluteX, y: positionAbsoluteY, width: nextWidth, height: nextHeight });
  };
  const keyboardControlStyle = { minWidth: controlSize, minHeight: controlSize };
  return (
    <article
      className={`canvas-node-card canvas-node-primary ${hasMedia ? "canvas-node-primary-media" : "canvas-node-primary-text"} ${selected ? "selected" : ""} ${stale ? "stale" : ""}`}
      style={{ "--canvas-resize-hit-size": `${controlSize}px`, "--canvas-label-scale": Math.max(1, 0.8 / Math.max(zoom, 0.1)) } as CSSProperties}
      data-primary-canvas-node
      data-canvas-preview-state={preview.state}
      role="group"
      tabIndex={0}
      aria-label={`${node.title}${selected ? ", selected" : ""}. Canvas tile`}
      onClick={(event) => selectFromPointer(event, node.nodeId, data.onSelect)}
      onKeyDown={(event) => selectFromKeyboard(event, node.nodeId, data.onSelect)}
    >
      <Handle type="target" position={Position.Left} id="input" isConnectable={false} />
      <Handle type="source" position={Position.Right} id="output" isConnectable={false} />
      <NodeResizer
        isVisible={Boolean(selected && data.resizable)}
        minWidth={PRIMARY_MIN_WIDTH}
        minHeight={PRIMARY_MIN_HEIGHT}
        maxWidth={PRIMARY_MAX_WIDTH}
        maxHeight={PRIMARY_MAX_HEIGHT}
        keepAspectRatio={hasMedia}
        handleClassName="canvas-node-resize-handle"
        lineClassName="canvas-node-resize-line"
        onResizeEnd={(_, geometry) => data.onResizeEnd?.(node.nodeId, geometry)}
      />
      {selected && data.resizable && <div className="canvas-node-keyboard-resize nodrag nopan" role="group" aria-label={`Resize ${node.title}`} onClick={(event) => event.stopPropagation()} onPointerDown={(event) => event.stopPropagation()}><button type="button" style={keyboardControlStyle} className="studio-icon-button" aria-label={`Make ${node.title} smaller`} onClick={() => resizeWithKeyboard(0.9)}>−</button><button type="button" style={keyboardControlStyle} className="studio-icon-button" aria-label={`Make ${node.title} larger`} onClick={() => resizeWithKeyboard(1.1)}>+</button></div>}
      {selected && <span className="sr-only">Selected Canvas tile</span>}
      <header className="canvas-tile-title"><StudioIcon name={node.kind === "video" ? "video" : node.kind === "image" ? "reference" : "draft"} /><h3 title={node.title}>{node.title}</h3><SelectionButton node={node} selected={selected} onSelect={data.onSelect} /></header>
      {preview.binding && hasMedia ? <div className="canvas-primary-media-stage"><CanvasTileMedia key={`${preview.binding.bindingId}:${preview.binding.previewUrl ?? preview.binding.thumbnailUrl ?? ""}`} node={node} binding={preview.binding} loadAssetMedia={data.loadAssetMedia} />{preview.state === "candidate" && <span className="canvas-candidate-preview-label">Candidate preview · review required</span>}</div> : <div className="canvas-primary-text-stage"><span aria-hidden="true">{node.kind === "brief" || node.kind === "text" || node.kind === "script" ? "Aa" : "◇"}</span><p>{node.instruction || "Shape this part of the project."}</p></div>}
      <footer className="canvas-primary-tile-meta"><span className="canvas-kind-label">{kindLabel(node.kind)}</span><span className={`canvas-node-status canvas-node-status-${node.status}`}>{stale ? "Stale" : statusLabels[node.status]}</span></footer>
      {preview.state === "current" && <p className="canvas-node-output">Selected output</p>}
      {candidate && <div className="canvas-candidate-actions" role="group" aria-label={`${node.title} candidate review`}><p className="canvas-node-output">Candidate only · not adopted</p><button type="button" className="secondary-button tiny nodrag nopan" aria-label={`Adopt candidate for ${node.title}`} disabled={!candidateAdoptable} title={!candidateAdoptable ? "A canonical candidate checksum is required before adoption." : undefined} onClick={adoptCandidate}>Adopt</button>{!candidateAdoptable && <span className="canvas-candidate-disabled-reason" role="status">Canonical checksum required before adoption.</span>}</div>}
      {node.progress !== null && node.progress !== undefined && node.status === "running" && <progress className="canvas-node-progress" max={100} value={node.progress}>{node.progress}%</progress>}
      {stale && <span className="canvas-stale-badge" role="status">Stale upstream · {staleReason}</span>}
    </article>
  );
}

function ProductionGraphNode({ data, selected }: NodeProps<CanvasFlowNode>) {
  const node = data.canvasNode;
  const binding = previewBinding(node).binding;
  const preview = binding?.thumbnailUrl ?? binding?.previewUrl ?? undefined;
  const stale = node.status === "stale" || Boolean(node.staleInputs?.length);
  return (
    <article className={`canvas-node-card ${selected ? "selected" : ""} ${stale ? "stale" : ""}`} data-node-id={node.nodeId} data-node-kind={node.kind} role="group" tabIndex={0} aria-label={`${node.title}${selected ? ", selected" : ""}. Canvas node`} onClick={(event) => selectFromPointer(event, node.nodeId, data.onSelect)} onKeyDown={(event) => selectFromKeyboard(event, node.nodeId, data.onSelect)}>
      <Handle type="target" position={Position.Left} id="input" aria-label={`${node.title} input`} />
      {/* Reference edges are mutated only through CanvasReferencesPanel.  The
          visible handle documents the semantic slot without allowing the
          generic React Flow onConnect path to emit a depends_on edge. */}
      <Handle type="target" position={Position.Left} id="reference" style={{ top: "72%" }} isConnectable={false} aria-label={`${node.title} reference`} />
      <SelectionButton node={node} selected={selected} onSelect={data.onSelect} />
      <header className="canvas-node-header"><span className="canvas-node-kind">{kindLabel(node.kind)}</span><span className={`canvas-node-status canvas-node-status-${node.status}`}>{stale ? "Stale" : statusLabels[node.status]}</span></header>
      <h3>{node.title}</h3>
      {node.instruction && <p className="canvas-node-instruction">{node.instruction}</p>}
      {binding && preview && <div className="canvas-node-preview canvas-node-advanced-media"><CanvasTileMedia key={`${binding.bindingId}:${binding.previewUrl ?? binding.thumbnailUrl ?? ""}`} node={node} binding={binding} loadAssetMedia={data.loadAssetMedia} compact /></div>}
      {node.currentOutput && <p className="canvas-node-output">Selected output</p>}
      {!node.currentOutput && (node.candidates?.length ?? 0) > 0 && <p className="canvas-node-output">{node.candidates?.length} candidate{node.candidates?.length === 1 ? "" : "s"}</p>}
      {node.progress !== null && node.progress !== undefined && node.status === "running" && <progress className="canvas-node-progress" max={100} value={node.progress}>{node.progress}%</progress>}
      {stale && <span className="canvas-stale-badge" role="status">Stale upstream</span>}
      <Handle type="source" position={Position.Right} id="output" aria-label={`${node.title} output`} />
    </article>
  );
}

/** Semantic Canvas node projected as a media-first Primary tile or technical Advanced node. */
export function CanvasNode(props: NodeProps<CanvasFlowNode>) {
  return props.data.presentation === "primary" ? <PrimaryCanvasTile {...props} /> : <ProductionGraphNode {...props} />;
}

export default CanvasNode;
