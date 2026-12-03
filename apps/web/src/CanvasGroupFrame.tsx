import { useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import { NodeResizer, type NodeProps } from "@xyflow/react";
import type { CanvasFlowNode } from "./canvas/canvasProjection";

const GROUP_MIN_WIDTH = 280;
const GROUP_MIN_HEIGHT = 180;
const GROUP_MAX_WIDTH = 2400;
const GROUP_MAX_HEIGHT = 1800;

function stopControlEvent(event: { stopPropagation: () => void }): void {
  event.stopPropagation();
}

function selectFrame(event: ReactMouseEvent<HTMLElement>, groupId: string, onSelect?: (groupId: string) => void): void {
  if (event.target instanceof Element && event.target.closest("button, input, textarea, select")) return;
  onSelect?.(groupId);
}

function selectFrameFromKeyboard(event: ReactKeyboardEvent<HTMLElement>, groupId: string, onSelect?: (groupId: string) => void): void {
  if (event.key !== "Enter" && event.key !== " ") return;
  if (event.target instanceof Element && event.target.closest("button, input, textarea, select")) return;
  event.preventDefault();
  onSelect?.(groupId);
}

/**
 * A display-only frame projected from a semantic CanvasGroup. The frame is a
 * regular React Flow node only so viewport transforms and drag boundaries stay
 * consistent with tiles; membership and title are never stored in layout.
 */
export function CanvasGroupFrame({ data, selected, width, height, positionAbsoluteX, positionAbsoluteY }: NodeProps<CanvasFlowNode>) {
  const group = data.canvasGroup;
  const [editing, setEditing] = useState(false);
  const [draftTitle, setDraftTitle] = useState(group?.title ?? "Canvas group");
  if (!group) return null;
  const frameWidth = width ?? GROUP_MIN_WIDTH;
  const frameHeight = height ?? GROUP_MIN_HEIGHT;
  const commitTitle = () => {
    const title = draftTitle.trim().slice(0, 240);
    if (title && title !== group.title) data.onRenameGroup?.(group.groupId, title);
    setEditing(false);
  };
  const titleInput = editing ? <input
    className="canvas-group-frame-title-input nodrag nopan"
    value={draftTitle}
    maxLength={240}
    aria-label={`Rename ${group.title}`}
    autoFocus
    onChange={(event) => setDraftTitle(event.target.value)}
    onBlur={commitTitle}
    onKeyDown={(event) => {
      if (event.key === "Enter") { event.preventDefault(); commitTitle(); }
      if (event.key === "Escape") { event.preventDefault(); setDraftTitle(group.title); setEditing(false); }
    }}
    onClick={stopControlEvent}
    onPointerDown={stopControlEvent}
  /> : <h3>{group.title}</h3>;
  const resizeGeometry = {
    x: positionAbsoluteX ?? 0,
    y: positionAbsoluteY ?? 0,
    width: frameWidth,
    height: frameHeight,
  };
  return <section
    className={`canvas-group-frame ${selected ? "selected" : ""}`}
    role="group"
    tabIndex={0}
    aria-label={`${group.title}. Canvas group frame`}
    data-canvas-group-frame
    data-canvas-group-id={group.groupId}
    onClick={(event) => selectFrame(event, group.groupId, data.onSelectGroup)}
    onKeyDown={(event) => selectFrameFromKeyboard(event, group.groupId, data.onSelectGroup)}
    style={{ "--canvas-group-frame-width": `${frameWidth}px`, "--canvas-group-frame-height": `${frameHeight}px` } as CSSProperties}
  >
    <NodeResizer
      isVisible={Boolean(selected && data.resizable)}
      minWidth={GROUP_MIN_WIDTH}
      minHeight={GROUP_MIN_HEIGHT}
      maxWidth={GROUP_MAX_WIDTH}
      maxHeight={GROUP_MAX_HEIGHT}
      handleClassName="canvas-group-frame-resize-handle"
      lineClassName="canvas-group-frame-resize-line"
      onResizeEnd={(_, geometry) => data.onGroupResizeEnd?.(group.groupId, { ...resizeGeometry, ...geometry })}
    />
    <header className="canvas-group-frame-header">
      <div className="canvas-group-frame-heading">{titleInput}<span>{group.nodeIds.length} {group.nodeIds.length === 1 ? "node" : "nodes"}</span></div>
      {selected && <div className="canvas-group-frame-actions" role="toolbar" aria-label={`${group.title} actions`}>
        <button type="button" className="secondary-button tiny nodrag nopan" onClick={(event) => { stopControlEvent(event); setDraftTitle(group.title); setEditing(true); }} aria-label={`Rename ${group.title}`}>Rename</button>
        <button type="button" className="secondary-button tiny nodrag nopan" onClick={(event) => { stopControlEvent(event); data.onGroupAction?.(group.groupId, "ungroup"); }} aria-label={`Ungroup ${group.title}`}>Ungroup</button>
        {data.canConvertGroupToStoryboard && <button type="button" className="secondary-button tiny nodrag nopan" onClick={(event) => { stopControlEvent(event); data.onGroupAction?.(group.groupId, "convert-storyboard"); }} aria-label={`Create Storyboard from ${group.title}`}>Storyboard</button>}
      </div>}
    </header>
    <p className="canvas-group-frame-hint">Frame · semantic group</p>
  </section>;
}

export default CanvasGroupFrame;
