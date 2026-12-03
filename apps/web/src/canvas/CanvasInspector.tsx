import { useEffect, useState } from "react";
import type { CanvasAction, CanvasNode } from "../api/canvasTypes";
import { CanvasReviewPanel } from "./CanvasReviewPanel";
import { scrubCanvasDisplayText } from "./semanticDisplay";

/**
 * Server-catalog gate for the generic Canvas reference set.  `blocked` is
 * intentionally distinct from `required`: unknown catalog state, an
 * unavailable selection, and a capacity mismatch must disable the action
 * without presenting a checkbox that could be mistaken for authorization.
 */
export interface CanvasMeteredReferenceGate {
  required: boolean;
  blocked: boolean;
  reason?: string;
}

export interface CanvasInspectorProps {
  node?: CanvasNode;
  onAction: (action: CanvasAction) => void;
  onOpen?: (target: "image" | "h3" | "video" | "pipeline" | "asset" | "gallery") => void;
  onHandoff?: (node: CanvasNode) => void;
  onHistory?: (node: CanvasNode) => void;
  onClose?: () => void;
  busy?: boolean;
  meteredReferenceGate?: CanvasMeteredReferenceGate;
  /** Semantic revision/model identity used to clear an old acknowledgement. */
  meteredReferenceRevisionKey?: string;
}

const statusCopy: Record<CanvasNode["status"], string> = {
  draft: "This node is ready for a semantic action.",
  ready: "The node has all required inputs.",
  queued: "The existing Studio queue is preparing this node.",
  running: "The existing Studio worker is processing this node.",
  review: "Review the candidate output before adopting it.",
  accepted: "The current output is adopted for downstream work.",
  stale: "An upstream binding changed. Regenerate or request a revision.",
  failed: "The underlying run needs attention; the prior output remains available.",
  blocked: "A verified capability or required input is unavailable.",
};

function action(actionType: CanvasAction["actionType"], nodeId: string, payload?: Record<string, unknown>): CanvasAction {
  return { actionType, nodeId, payload };
}

export function CanvasInspector({ node, onAction, onOpen, onHandoff, onHistory, onClose, busy = false, meteredReferenceGate, meteredReferenceRevisionKey = "" }: CanvasInspectorProps) {
  const [meteredConfirmed, setMeteredConfirmed] = useState(false);
  const gate = meteredReferenceGate ?? { required: false, blocked: false };
  useEffect(() => {
    setMeteredConfirmed(false);
  }, [gate.blocked, gate.required, meteredReferenceRevisionKey, node?.execution?.modelId, node?.nodeId]);
  if (!node) {
    return <aside className="canvas-inspector canvas-inspector-empty" aria-label="Canvas inspector"><p className="eyebrow">CANVAS INSPECTOR</p><h2>Select a node</h2><p>Choose a semantic node to inspect its inputs, candidates, review gate, and handoff actions.</p></aside>;
  }
  const stale = node.status === "stale" || Boolean(node.staleInputs?.length);
  const generationDisabled = busy || node.status === "running" || node.status === "queued" || gate.blocked || (gate.required && !meteredConfirmed);
  const submitGeneration = (actionType: "generate" | "regenerate") => {
    if (generationDisabled) return;
    // Acknowledgements are single-use. Reset before dispatch so a new
    // Generate/Regenerate action can never inherit a previous confirmation.
    setMeteredConfirmed(false);
    onAction(action(actionType, node.nodeId, gate.required ? { accept_metered_generation: true } : undefined));
  };
  return (
    <aside className="canvas-inspector" aria-label="Canvas inspector">
      <div className="canvas-inspector-heading"><div><p className="eyebrow">CANVAS INSPECTOR</p><h2>{scrubCanvasDisplayText(node.title)}</h2></div>{onClose && <button className="icon-button" type="button" aria-label="Close Canvas inspector" onClick={onClose}>×</button>}</div>
      <div className="canvas-inspector-meta"><span className="canvas-node-kind">{node.kind}</span><span className={`canvas-node-status canvas-node-status-${node.status}`}>{stale ? "Stale" : node.status}</span></div>
      <p className="canvas-inspector-copy">{statusCopy[node.status]}</p>
      {node.instruction && <section className="canvas-inspector-section"><p className="eyebrow">INSTRUCTION</p><p>{scrubCanvasDisplayText(node.instruction)}</p></section>}
      {node.execution && <section className="canvas-inspector-section"><p className="eyebrow">EXECUTION</p><p>{scrubCanvasDisplayText(node.execution.summary ?? node.execution.kind)}</p>{node.execution.modelId && <small>Server-selected model</small>}{node.execution.workflowSelectorId && <small>Verified workflow selector</small>}</section>}
      {stale && <section className="canvas-inspector-warning" role="status"><strong>Upstream changed</strong><p>{scrubCanvasDisplayText(node.staleInputs?.[0]?.reason ?? "This node is stale until its input binding is regenerated.")}</p></section>}
      {node.currentOutput && <section className="canvas-inspector-section"><p className="eyebrow">ADOPTED OUTPUT</p><p>{scrubCanvasDisplayText(node.currentOutput.label ?? "Selected output")}</p><small>Bound output remains traceable through the Canvas revision.</small></section>}
      {(node.candidates?.length ?? 0) > 0 && <section className="canvas-inspector-section" aria-label="Candidate outputs"><p className="eyebrow">CANDIDATES</p><div className="canvas-candidate-list">{node.candidates?.map((candidate, index) => <div className="canvas-candidate" key={candidate.bindingId}><span>{scrubCanvasDisplayText(candidate.label ?? `Candidate ${index + 1}`)}</span><button className="secondary-button" type="button" onClick={() => onAction(action("adopt_output", node.nodeId, { candidateId: candidate.bindingId }))} disabled={busy}>{node.currentOutput?.bindingId === candidate.bindingId ? "Adopted" : "Adopt output"}</button></div>)}</div></section>}
      {node.kind === "review" && <CanvasReviewPanel node={node} onAction={onAction} disabled={busy} />}
      <section className="canvas-inspector-actions" aria-label="Canvas semantic actions">
        {(gate.blocked || gate.required) && <div className="canvas-metered-confirmation" role="group" aria-label="Metered generation confirmation">
          {gate.blocked
            ? <p className="canvas-inspector-warning" role="status"><strong>Generation unavailable</strong><span>{scrubCanvasDisplayText(gate.reason ?? "Reference billing policy is unavailable; reload the Canvas before generating.")}</span></p>
            : <label className="checkbox-label"><input type="checkbox" checked={meteredConfirmed} onChange={(event) => setMeteredConfirmed(event.target.checked)} /> I understand this generation may incur provider charges.</label>}
        </div>}
        {(node.kind === "image" || node.kind === "video" || node.kind === "audio" || node.kind === "pipeline" || node.kind === "edit" || node.kind === "export") && <button className="primary-button" type="button" onClick={() => submitGeneration(stale ? "regenerate" : "generate")} disabled={generationDisabled}>{stale ? "Regenerate" : "Generate"}</button>}
        {node.currentOutput && <button className="secondary-button" type="button" onClick={() => onAction(action("request_revision", node.nodeId, { instruction: node.instruction ?? "Revise this output" }))} disabled={busy}>Request revision</button>}
      </section>
      <section className="canvas-inspector-handoff" aria-label="Open in existing workspace"><p className="eyebrow">OPEN IN EXISTING WORKSPACE</p><div className="canvas-handoff-buttons"><button className="text-button" type="button" onClick={() => onOpen?.("image")}>Image</button><button className="text-button" type="button" onClick={() => onOpen?.("h3")}>H3</button><button className="text-button" type="button" onClick={() => onOpen?.("video")}>Video</button><button className="text-button" type="button" onClick={() => onOpen?.("pipeline")}>Pipeline</button><button className="text-button" type="button" onClick={() => onOpen?.("asset")}>Asset</button><button className="text-button" type="button" onClick={() => onOpen?.("gallery")}>Gallery</button>{onHistory && <button className="text-button" type="button" onClick={() => onHistory(node)}>History</button>}{onHandoff && <button className="secondary-button" type="button" onClick={() => onHandoff(node)} disabled={!node.currentOutput}>Handoff</button>}</div></section>
    </aside>
  );
}

export default CanvasInspector;
