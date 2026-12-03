import { Panel, useReactFlow, useViewport, useNodes } from "@xyflow/react";
import { StudioIcon } from "../StudioIcon";

export function CanvasViewportToolbar() {
  const flow = useReactFlow();
  const viewport = useViewport();
  const nodes = useNodes();
  const selected = nodes.filter(node => node.selected && node.type !== "group-frame");
  return <Panel position="bottom-left" className="canvas-viewport-toolbar"><div role="toolbar" aria-label="Canvas viewport">
    <button aria-label="Fit graph" title="Fit graph" onClick={() => void flow.fitView({ padding: 0.18, minZoom: 0.1, duration: 180 })}><StudioIcon name="fit" /><span>Fit</span></button>
    <button aria-label="Focus selected nodes" title="Focus selected nodes" disabled={!selected.length} onClick={() => void flow.fitView({ nodes: selected, padding: 0.8, maxZoom: 1, duration: 180 })}><StudioIcon name="actual-size" /></button>
    <button aria-label="Zoom out graph" title="Zoom out" onClick={() => void flow.zoomOut()}><StudioIcon name="zoom-out" /></button>
    <input aria-label="Graph zoom" type="range" min={0.1} max={2} step={0.05} value={viewport.zoom} onChange={event => void flow.zoomTo(Number(event.target.value))} />
    <button aria-label="Graph 100%" title="100%" onClick={() => void flow.zoomTo(1)}>{Math.round(viewport.zoom * 100)}%</button>
    <button aria-label="Zoom in graph" title="Zoom in" onClick={() => void flow.zoomIn()}><StudioIcon name="zoom-in" /></button>
  </div></Panel>;
}
