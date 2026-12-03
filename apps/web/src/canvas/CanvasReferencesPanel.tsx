import { useId, useMemo } from "react";
import type { CanvasGraph, CanvasNode, CanvasPresentation } from "../api/canvasTypes";
import { getCanvasReferenceSelection, type CanvasReferenceCandidate } from "./canvasReferences";

export interface CanvasReferencesPanelProps {
  graph: CanvasGraph;
  /** Exactly one selected node is the target; an empty value renders guidance. */
  targetNode?: CanvasNode;
  presentation?: CanvasPresentation;
  busy?: boolean;
  archived?: boolean;
  /** Exact server-declared generic reference capacity for the selected
   * execution. The default keeps legacy/unknown Canvas targets at three. */
  max?: number;
  onAdd?: (sourceNodeId: string, targetNodeId: string) => void | Promise<void>;
  onRemove?: (edgeId: string) => void | Promise<void>;
}

function CandidateReason({ candidate, id }: { candidate: CanvasReferenceCandidate; id: string }) {
  // Keep reasons available to the disabled control via aria-describedby without
  // competing with the workspace's single live status announcement.
  return candidate.reason ? <span id={id} className="canvas-reference-candidate-reason">{candidate.reason}</span> : null;
}

function ReferenceLineage({ edge }: { edge?: CanvasGraph["edges"][number] }) {
  const fields: Array<[string, string | null | undefined]> = [
    ["Source type", edge?.boundSourceType],
    ["Source ID", edge?.boundSourceId],
    ["Checksum", edge?.boundSourceChecksum],
    ["Asset", edge?.boundAssetId],
    ["OutputVersion", edge?.boundOutputVersionId],
    ["Run", edge?.boundRunId],
  ];
  return <dl className="canvas-reference-lineage" data-reference-lineage="true">{fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? "Unavailable"}</dd></div>)}</dl>;
}

/**
 * Small semantic reference-set editor shared by Primary and Advanced Canvas.
 * Primary deliberately renders no opaque lineage IDs; Advanced may show the
 * source node identity as an explicit technical aid while using the exact same
 * hydrated graph-derived set.
 */
export function CanvasReferencesPanel({ graph, targetNode, presentation = "primary", busy = false, archived = false, max, onAdd, onRemove }: CanvasReferencesPanelProps) {
  const reasonPrefix = `canvas-reference-reason-${useId().replace(/:/g, "")}`;
  const selection = useMemo(() => targetNode ? getCanvasReferenceSelection(graph, targetNode.nodeId, max) : undefined, [graph, max, targetNode]);
  const technical = presentation !== "primary";
  const panelLabel = targetNode ? `References for ${targetNode.title}` : "Canvas references";
  if (!selection) {
    return <section className="canvas-reference-panel panel-card" aria-label={panelLabel} data-canvas-reference-panel="true"><div className="canvas-reference-heading"><div><p className="eyebrow">REFERENCE SET</p><h2>Choose an image target</h2></div></div><p className="canvas-reference-copy">Select one image node to add adopted sources. Candidate-only and unavailable outputs stay disabled.</p></section>;
  }
  const targetReasonId = `${reasonPrefix}-target`;
  return (
    <section className="canvas-reference-panel panel-card" aria-label={panelLabel} data-canvas-reference-panel="true" data-reference-target-supported={selection.targetSupported ? "true" : "false"}>
        <div className="canvas-reference-heading">
        <div><p className="eyebrow">REFERENCE SET</p><h2>{targetNode?.title ?? "Image target"}</h2></div>
        <span className="canvas-reference-count" aria-label={`${selection.current.length} of ${selection.max} references selected`}>{selection.current.length}/{selection.max}</span>
      </div>
      <p className="canvas-reference-copy">Add explicit adopted image sources. Provider/model capability is validated by the server; unsupported combinations fail closed.</p>
      {!selection.targetSupported && <p id={targetReasonId} className="canvas-reference-warning" role="status">{selection.targetReason}</p>}
      {selection.targetSupported && selection.current.length === 0 && <p className="canvas-reference-empty">No references selected yet.</p>}
      {selection.current.length > 0 && <section className="canvas-reference-current" aria-labelledby={`${reasonPrefix}-current-heading`}>
        <div className="canvas-reference-section-heading"><h3 id={`${reasonPrefix}-current-heading`}>Current references</h3><span>{selection.current.length}</span></div>
        <ol className="canvas-reference-list">
          {selection.current.map((reference, index) => {
            const edge = graph.edges.find((candidate) => candidate.targetNodeId === selection.targetNodeId && candidate.sourceNodeId === reference.sourceNodeId && candidate.relation === "reference" && candidate.sourceSlot === "output" && candidate.targetSlot === "reference");
            const label = reference.title || `Reference ${index + 1}`;
            return <li key={`${reference.sourceNodeId}-${index}`} className="canvas-reference-item" data-reference-state="selected"><div><strong>{label}</strong>{technical && <><small>source node {reference.sourceNodeId} · output → reference</small><ReferenceLineage edge={edge} /></>}{reference.reason && <span className="canvas-reference-candidate-reason">{reference.reason}</span>}</div>{edge && <button type="button" className="secondary-button tiny" disabled={busy || archived} aria-label={`Remove ${label} from references`} onClick={() => onRemove?.(edge.edgeId)}>Remove</button>}</li>;
          })}
        </ol>
      </section>}
      <section className="canvas-reference-candidates" aria-labelledby={`${reasonPrefix}-available-heading`}>
        <div className="canvas-reference-section-heading"><h3 id={`${reasonPrefix}-available-heading`}>Available sources</h3><span>{selection.candidates.filter((candidate) => candidate.state === "eligible").length}</span></div>
        <ul className="canvas-reference-list">
          {selection.candidates.map((candidate, index) => {
            // Keep the accessibility relationship opaque in Primary; source
            // node IDs only cross the semantic action closure (or are shown in
            // explicit Advanced technical presentation).
            const reasonId = `${reasonPrefix}-candidate-${index}`;
            const enabled = selection.targetSupported && candidate.state === "eligible" && !busy && !archived;
            const label = candidate.title || "Canvas source";
            return <li key={candidate.sourceNodeId} className={`canvas-reference-item canvas-reference-${candidate.state}`} data-reference-state={candidate.state}>
              <div><strong>{label}</strong>{technical && <small>source node {candidate.sourceNodeId}</small>}{candidate.reason && <CandidateReason candidate={candidate} id={reasonId} />}</div>
              <button type="button" className="secondary-button tiny" disabled={!enabled} aria-describedby={candidate.reason ? reasonId : !selection.targetSupported ? targetReasonId : undefined} aria-label={`Add ${label} as reference`} title={candidate.reason} onClick={() => { if (enabled) void onAdd?.(candidate.sourceNodeId, selection.targetNodeId); }}>Add</button>
            </li>;
          })}
        </ul>
        {selection.candidates.length === 0 && selection.targetSupported && <p className="canvas-reference-empty">No other Canvas nodes are available.</p>}
      </section>
    </section>
  );
}

export default CanvasReferencesPanel;
