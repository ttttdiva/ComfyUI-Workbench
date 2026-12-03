import { useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { ImageEditRegion, ImageNormalizedBox, ImageRegionOperation, ImageRegionPlan } from "../api/imageGenerationTypes";
import { IMAGE_REGION_LIMIT, IMAGE_REGION_OPERATIONS, imageRegionPlanIssue } from "../api/imageRegionSemantics";
import { Button, Field, Input, Notice, Select, Textarea } from "../StudioPrimitives";
import "./ImageRegionEditor.css";

export interface ImageRegionEditorProps {
  value: ImageRegionPlan;
  onChange: (value: ImageRegionPlan) => void;
  sourceURL?: string;
  sourceWidth?: number;
  sourceHeight?: number;
  /** Change the React key when the source/model changes to discard local undo history. */
  supportedOperations?: readonly ImageRegionOperation[];
  sources?: readonly { assetId: string; label: string }[];
  disabled?: boolean;
}

const LABELS: Record<ImageRegionOperation, string> = { create: "Create", keep: "Keep anchor", move: "Move / resize", replace: "Replace", remove: "Remove" };
const INITIAL_BOX: ImageNormalizedBox = { x: 0.2, y: 0.2, width: 0.6, height: 0.6 };
const copy = (plan: ImageRegionPlan): ImageRegionPlan => JSON.parse(JSON.stringify(plan)) as ImageRegionPlan;
const rounded = (value: number) => Math.round(value * 10000) / 10000;
const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value));

export function fitRegionBox(box: ImageNormalizedBox): ImageNormalizedBox {
  const width = rounded(clamp(box.width, 0.002, 1));
  const height = rounded(clamp(box.height, 0.002, 1));
  return { x: rounded(clamp(box.x, 0, 1 - width)), y: rounded(clamp(box.y, 0, 1 - height)), width, height };
}

function updateBox(row: ImageEditRegion, side: "sourceBox" | "targetBox", box: ImageNormalizedBox): ImageEditRegion {
  return row.operation === "keep" ? { ...row, sourceBox: box, targetBox: { ...box } } : { ...row, [side]: box };
}

type Drag = { pointerId: number; startX: number; startY: number; regionId: string; side: "sourceBox" | "targetBox"; mode: "draw" | "move" | "resize"; initial: ImageRegionPlan; base: ImageNormalizedBox; next: ImageRegionPlan };

/** Shared provider-neutral editor. Source and output frames are separate, so
 * a changed output ratio can never reinterpret coordinates on a letterbox. */
export function ImageRegionEditor({ value, onChange, sourceURL, sourceWidth, sourceHeight, supportedOperations = IMAGE_REGION_OPERATIONS, sources = [], disabled = false }: ImageRegionEditorProps) {
  const [selectedId, setSelectedId] = useState(value.regions[0]?.regionId ?? "");
  const [side, setSide] = useState<"sourceBox" | "targetBox">(value.kind === "edit" ? "sourceBox" : "targetBox");
  const [drawing, setDrawing] = useState(false);
  const [preview, setPreview] = useState<ImageRegionPlan>();
  const [historyVersion, setHistoryVersion] = useState(0);
  const history = useRef<{ past: ImageRegionPlan[]; future: ImageRegionPlan[] }>({ past: [], future: [] });
  const stage = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag>();
  const plan = preview ?? value;
  const selected = plan.regions.find((row) => row.regionId === selectedId);
  const operations = value.kind === "layout" ? supportedOperations.filter((operation) => operation === "create") : supportedOperations;
  const activeSide = value.kind === "layout" ? "targetBox" : side;
  const sourceSide = activeSide === "sourceBox";
  const frameAspect = sourceSide && sourceWidth && sourceHeight ? `${sourceWidth} / ${sourceHeight}` : value.targetAspectRatio.replace(":", " / ");
  const issue = imageRegionPlanIssue(plan, { allowUnboundSource: true });
  void historyVersion;

  const commit = (next: ImageRegionPlan) => {
    if (disabled || JSON.stringify(next) === JSON.stringify(value)) return;
    history.current = { past: [...history.current.past.slice(-49), copy(value)], future: [] };
    setHistoryVersion((current) => current + 1);
    onChange(next);
  };
  const changeRow = (regionId: string, transform: (row: ImageEditRegion) => ImageEditRegion) => commit({ ...value, regions: value.regions.map((row) => row.regionId === regionId ? transform(row) : row) });
  const nextId = () => { let index = 1; while (value.regions.some((row) => row.regionId === `region_${index}`)) index += 1; return `region_${index}`; };
  const newRow = (box: ImageNormalizedBox): ImageEditRegion => {
    const operation = value.kind === "layout" ? "create" : sourceSide ? (operations.includes("replace") ? "replace" : operations.find((item) => item !== "create") ?? "create") : operations.includes("create") ? "create" : operations[0];
    return { regionId: nextId(), operation, description: "", ...(operation !== "create" ? { sourceBox: { ...box }, ...(sources[0] ? { sourceAssetId: sources[0].assetId } : {}) } : {}), ...(operation !== "remove" ? { targetBox: { ...box } } : {}) };
  };
  const add = () => {
    if (disabled || value.regions.length >= IMAGE_REGION_LIMIT || !operations.length) return;
    const row = newRow({ ...INITIAL_BOX });
    setSelectedId(row.regionId);
    commit({ ...value, regions: [...value.regions, row] });
  };
  const remove = (regionId: string) => commit({ ...value, regions: value.regions.filter((row) => row.regionId !== regionId) });
  const undo = (redo = false) => {
    if (disabled) return;
    const from = redo ? history.current.future : history.current.past;
    const next = from.pop(); if (!next) return;
    (redo ? history.current.past : history.current.future).push(copy(value));
    setHistoryVersion((current) => current + 1);
    onChange(next);
  };
  const point = (event: PointerEvent) => {
    const bounds = stage.current!.getBoundingClientRect();
    return { x: clamp((event.clientX - bounds.left) / bounds.width, 0, 1), y: clamp((event.clientY - bounds.top) / bounds.height, 0, 1) };
  };
  const pointerDown = (event: PointerEvent<HTMLElement>, regionId?: string, resize = false) => {
    if (disabled || event.button !== 0 || !stage.current) return;
    if (!regionId && (!drawing || value.regions.length >= IMAGE_REGION_LIMIT || !operations.length)) return;
    event.preventDefault(); event.stopPropagation();
    const start = point(event);
    const row = regionId ? value.regions.find((item) => item.regionId === regionId) : newRow({ x: start.x, y: start.y, width: 0.002, height: 0.002 });
    if (!row) return;
    const box = row[activeSide]; if (!box) return;
    const initial = regionId ? copy(value) : { ...copy(value), regions: [...value.regions, row] };
    drag.current = { pointerId: event.pointerId, startX: start.x, startY: start.y, regionId: row.regionId, side: activeSide, mode: regionId ? resize ? "resize" : "move" : "draw", initial, base: { ...box }, next: initial };
    stage.current.setPointerCapture?.(event.pointerId);
    setSelectedId(row.regionId); setPreview(initial);
  };
  const pointerMove = (event: PointerEvent<HTMLDivElement>) => {
    const state = drag.current; if (!state || state.pointerId !== event.pointerId) return;
    const current = point(event); const dx = current.x - state.startX; const dy = current.y - state.startY;
    const box = state.mode === "draw" ? fitRegionBox({ x: Math.min(state.startX, current.x), y: Math.min(state.startY, current.y), width: Math.abs(dx), height: Math.abs(dy) })
      : state.mode === "resize" ? fitRegionBox({ ...state.base, width: clamp(state.base.width + dx, 0.002, 1 - state.base.x), height: clamp(state.base.height + dy, 0.002, 1 - state.base.y) })
        : fitRegionBox({ ...state.base, x: state.base.x + dx, y: state.base.y + dy });
    state.next = { ...state.initial, regions: state.initial.regions.map((row) => {
      if (row.regionId !== state.regionId) return row;
      // A freshly drawn edit starts with a same-size target. Later source/target
      // moves stay independent, while Keep anchors always remain equal.
      if (state.mode === "draw" && state.side === "sourceBox" && row.operation !== "remove") return { ...row, sourceBox: box, targetBox: { ...box } };
      return updateBox(row, state.side, box);
    }) };
    setPreview(state.next);
  };
  const finishPointer = (event: PointerEvent<HTMLDivElement>, cancel = false) => {
    const state = drag.current; if (!state || state.pointerId !== event.pointerId) return;
    drag.current = undefined; setPreview(undefined); setDrawing(false);
    if (!cancel) commit(state.next);
    if (stage.current?.hasPointerCapture?.(event.pointerId)) stage.current.releasePointerCapture(event.pointerId);
  };
  const keyDown = (event: KeyboardEvent<HTMLDivElement>, row: ImageEditRegion) => {
    if (disabled) return;
    if (event.key === "Delete" || event.key === "Backspace") { event.preventDefault(); event.stopPropagation(); remove(row.regionId); return; }
    const delta = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    const box = row[activeSide]; if (!delta || !box) return;
    event.preventDefault(); event.stopPropagation();
    const next = event.shiftKey ? { ...box, width: clamp(box.width + delta[0] * 0.01, 0.002, 1 - box.x), height: clamp(box.height + delta[1] * 0.01, 0.002, 1 - box.y) } : { ...box, x: box.x + delta[0] * 0.01, y: box.y + delta[1] * 0.01 };
    changeRow(row.regionId, (current) => updateBox(current, activeSide, fitRegionBox(next)));
  };

  return <section className="image-region-editor" aria-label={value.kind === "layout" ? "Region layout editor" : "Region edit editor"}>
    <Notice tone="info">Boxes guide composition and edits. Pixels outside a region, including shadows and lighting, may change.</Notice>
    <div className="image-region-toolbar">
      <Button onClick={add} disabled={disabled || plan.regions.length >= IMAGE_REGION_LIMIT || !operations.length}>Add region</Button>
      <Button aria-pressed={drawing} onClick={() => setDrawing(!drawing)} disabled={disabled || plan.regions.length >= IMAGE_REGION_LIMIT || !operations.length}>Draw region</Button>
      <Button onClick={() => undo()} disabled={disabled || !history.current.past.length}>Undo</Button>
      <Button onClick={() => undo(true)} disabled={disabled || !history.current.future.length}>Redo</Button>
    </div>
    {value.kind === "edit" && <div className="image-region-toolbar" role="group" aria-label="Region frame">
      <Button aria-pressed={sourceSide} onClick={() => { setSide("sourceBox"); setDrawing(false); }} disabled={disabled}>Source frame</Button>
      <Button aria-pressed={!sourceSide} onClick={() => { setSide("targetBox"); setDrawing(false); }} disabled={disabled}>Output frame</Button>
    </div>}
    <p className="form-hint">{sourceSide ? `Source frame${sourceWidth && sourceHeight ? ` · ${sourceWidth} × ${sourceHeight}` : ""}` : `Output frame · ${value.targetAspectRatio}`}. Arrow keys move a box; Shift + Arrow resizes. Delete removes a region.</p>
    <div ref={stage} className="image-region-stage" data-drawing={drawing} style={{ aspectRatio: frameAspect }} aria-label={sourceSide ? "Source region canvas" : "Output region canvas"} onPointerDown={(event) => pointerDown(event)} onPointerMove={pointerMove} onPointerUp={(event) => finishPointer(event)} onPointerCancel={(event) => finishPointer(event, true)}>
      {sourceSide && sourceURL && <img src={sourceURL} alt="Canonical source frame" draggable={false} />}
      {plan.regions.map((row, index) => { const box = row[activeSide]; return box && <div key={row.regionId} role="button" tabIndex={disabled ? -1 : 0} aria-label={`Region ${index + 1}: ${row.description || LABELS[row.operation]}`} aria-pressed={selectedId === row.regionId} className="image-region-box" style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.width * 100}%`, height: `${box.height * 100}%` }} onFocus={() => setSelectedId(row.regionId)} onClick={() => setSelectedId(row.regionId)} onPointerDown={(event) => pointerDown(event, row.regionId)} onKeyDown={(event) => keyDown(event, row)}>
        <span className="image-region-label">{index + 1} · {LABELS[row.operation]}</span><span className="image-region-resize" aria-hidden="true" onPointerDown={(event) => pointerDown(event, row.regionId, true)} />
      </div>; })}
    </div>
    {plan.regions.length > 0 && <Field label="Selected region"><Select aria-label="Selected region" value={selected?.regionId ?? ""} disabled={disabled} onChange={(event) => setSelectedId(event.target.value)}><option value="" disabled>Choose a region</option>{plan.regions.map((row, index) => <option key={row.regionId} value={row.regionId}>{index + 1}. {row.description || LABELS[row.operation]}</option>)}</Select></Field>}
    {selected && <div className="image-region-fields">
      <Field label="Region operation"><Select aria-label="Region operation" value={selected.operation} disabled={disabled || value.kind === "layout"} onChange={(event) => { const operation = event.target.value as ImageRegionOperation; changeRow(selected.regionId, (row) => { const sourceBox = row.sourceBox ?? row.targetBox ?? { ...INITIAL_BOX }; return { regionId: row.regionId, description: row.description, operation, ...(operation !== "create" ? { sourceBox, ...(row.sourceAssetId || sources[0] ? { sourceAssetId: row.sourceAssetId ?? sources[0].assetId } : {}) } : {}), ...(operation !== "remove" ? { targetBox: operation === "keep" ? { ...sourceBox } : row.targetBox ?? { ...sourceBox } } : {}) }; }); }}>
        {!operations.includes(selected.operation) && <option value={selected.operation} disabled>{LABELS[selected.operation]} · unsupported</option>}{operations.map((operation) => <option key={operation} value={operation}>{LABELS[operation]}</option>)}
      </Select></Field>
      <Field label="Region description" hint="Describe the subject or desired result in this region." required><Textarea aria-label="Region description" value={selected.description} rows={3} maxLength={32000} disabled={disabled} onChange={(event) => changeRow(selected.regionId, (row) => ({ ...row, description: event.target.value }))} /></Field>
      {selected.operation !== "create" && sources.length > 0 && <Field label="Region source"><Select aria-label="Region source" value={selected.sourceAssetId ?? ""} disabled={disabled} onChange={(event) => changeRow(selected.regionId, (row) => ({ ...row, sourceAssetId: event.target.value }))}><option value="" disabled>Choose a source</option>{sources.map((source) => <option key={source.assetId} value={source.assetId}>{source.label}</option>)}</Select></Field>}
      {selected[activeSide] ? <div className="image-region-coordinates">{(["x", "y", "width", "height"] as const).map((coordinate) => <Field key={coordinate} label={`${coordinate} (%)`}><Input aria-label={`Region ${coordinate} percent`} type="number" min={coordinate === "width" || coordinate === "height" ? 0.2 : 0} max={100} step={0.1} value={rounded(selected[activeSide]![coordinate] * 100)} disabled={disabled} onChange={(event) => { const number = event.target.valueAsNumber; if (!Number.isFinite(number)) return; changeRow(selected.regionId, (row) => updateBox(row, activeSide, fitRegionBox({ ...row[activeSide]!, [coordinate]: number / 100 }))); }} /></Field>)}</div> : <p className="form-hint">{selected.operation === "create" ? "Create has no source box. Edit it in the output frame." : "Remove has no output box. Edit it in the source frame."}</p>}
      <Button onClick={() => remove(selected.regionId)} disabled={disabled}>Delete region</Button>
    </div>}
    {issue && <Notice tone="warning" role="status">{issue}</Notice>}
  </section>;
}
