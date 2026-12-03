import { useState } from "react";
import type { CanvasAction, CanvasNode } from "../api/canvasTypes";
import { scrubCanvasDisplayText } from "./semanticDisplay";

export interface CanvasReviewPanelProps {
  node: CanvasNode;
  onAction: (action: CanvasAction) => void;
  disabled?: boolean;
}

export function CanvasReviewPanel({ node, onAction, disabled = false }: CanvasReviewPanelProps) {
  const [choice, setChoice] = useState("");
  const [freeText, setFreeText] = useState("");
  const choices = node.payload?.choices ?? [];
  const question = scrubCanvasDisplayText(node.payload?.question ?? "Review this candidate output.");
  const submit = (decision: "accepted" | "needs_revision" | "rejected") => onAction({ actionType: "submit_review", nodeId: node.nodeId, payload: { decision, choice: choice || undefined, freeText: freeText.trim() || undefined } });
  return (
    <section className="canvas-review-panel" aria-label="Canvas review gate">
      <p className="eyebrow">REVIEW GATE</p>
      <h3>{question}</h3>
      {choices.length > 0 && <div className="canvas-review-choices" role="radiogroup" aria-label="Review choices">{choices.map((item) => <label className="canvas-review-choice" key={item.id}><input type="radio" name={`canvas-review-${node.nodeId}`} value={item.id} checked={choice === item.id} onChange={() => setChoice(item.id)} disabled={disabled} /><span>{scrubCanvasDisplayText(item.label)}{item.recommended ? <small>Recommended</small> : null}</span></label>)}</div>}
      {node.payload?.allowFreeText !== false && <label className="field-label" htmlFor={`canvas-review-text-${node.nodeId}`}>Notes <textarea id={`canvas-review-text-${node.nodeId}`} value={freeText} onChange={(event) => setFreeText(event.target.value)} placeholder="Optional revision note" disabled={disabled} /></label>}
      <div className="canvas-review-actions"><button className="primary-button" type="button" onClick={() => submit("accepted")} disabled={disabled}>Accept</button><button className="secondary-button" type="button" onClick={() => submit("needs_revision")} disabled={disabled}>Needs revision</button><button className="text-button" type="button" onClick={() => submit("rejected")} disabled={disabled}>Reject</button></div>
    </section>
  );
}

export default CanvasReviewPanel;
