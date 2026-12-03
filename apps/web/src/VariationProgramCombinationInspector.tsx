import type {
  PromptAtomView,
  PromptComponent,
  PromptPlacementView,
  PromptProgramCombination,
  PromptStructuredSectionView,
} from "./api/variationProgramTypes";

export interface VariationProgramCombinationInspectorProps {
  combination: PromptProgramCombination;
  basePrompt?: string;
  baseNegativePrompt?: string;
  activeComponents: PromptComponent[];
  canProjectSequence: boolean;
  sequenceBusy: boolean;
  onCreateSequence: () => void;
}

const atomSummary = (atoms: PromptAtomView[] | undefined): string => {
  if (!atoms?.length) return "";
  return atoms.map((atom) => {
    const weight = atom.weight === 1 ? "" : ` [weight ${atom.weight}]`;
    const provenance = atom.componentRevisionId ? ` · ${atom.componentRevisionId}` : "";
    return `${atom.text}${weight}${provenance}`;
  }).join(", ");
};

const placementSummary = (placement: PromptPlacementView | undefined): string => {
  if (!placement) return "—";
  const center = `center (${placement.x.toFixed(3)}, ${placement.y.toFixed(3)})`;
  if (!placement.region) return center;
  const { x, y, width, height } = placement.region;
  return `${center}; region (${x.toFixed(3)}, ${y.toFixed(3)}, ${width.toFixed(3)} × ${height.toFixed(3)})`;
};

const jsonSummary = (value: Record<string, unknown> | undefined): string => value && Object.keys(value).length ? JSON.stringify(value) : "None";
const promptValue = (value: string | undefined): string => value?.trim() || "—";

function poseFrameCountFor(combination: PromptProgramCombination, components: PromptComponent[]): number | undefined {
  if (combination.poseFrameCount !== undefined) return combination.poseFrameCount;
  const poseMember = combination.members.find((member) => member.roleId === "pose");
  const component = poseMember && components.find((item) => item.componentId === poseMember.componentId && item.latestRevisionId === poseMember.componentRevisionId);
  return component?.latestRevision?.metadata.frameCount;
}

function sectionFor(combination: PromptProgramCombination, index: number): PromptStructuredSectionView | undefined {
  return combination.structured?.slots.find((section) => section.slotIndex === index) ?? combination.structured?.slots[index];
}

export function VariationProgramCombinationInspector({ combination, basePrompt, baseNegativePrompt, activeComponents, canProjectSequence, sequenceBusy, onCreateSequence }: VariationProgramCombinationInspectorProps) {
  const frameCount = poseFrameCountFor(combination, activeComponents);
  const slots = Array.from({ length: Math.max(combination.partySize, combination.slotPrompts.length) }, (_, index) => index);
  const structuredCommon = combination.structured?.common;
  const projectionUnavailable = frameCount !== undefined && frameCount > 1 && combination.sequenceProjection?.available === false;

  return <section className="variation-v2-combination-inspector" aria-label={`Combination ${combination.ordinal + 1} detail`} data-testid="variation-combination-inspector">
    <div className="section-heading">
      <div>
        <p className="eyebrow">INSPECTABLE V2 PLAN</p>
        <h3>Combination {combination.ordinal + 1} detail</h3>
      </div>
      {frameCount !== undefined && <span className="status-badge quiet">Pose frames: {frameCount}</span>}
    </div>
    <details open>
      <summary>Structured Character Scene</summary>
      <div className="variation-v2-structured-detail">
        <h4>Common / base</h4>
        <dl className="variation-v2-trace">
          <dt>Base request</dt>
          <dd>{promptValue(basePrompt)}</dd>
          <dt>Base negative request</dt>
          <dd>{promptValue(baseNegativePrompt)}</dd>
          <dt>Positive atoms</dt>
          <dd>{promptValue(atomSummary(structuredCommon?.positiveAtoms))}</dd>
          <dt>Common negative atoms</dt>
          <dd>{atomSummary(structuredCommon?.negativeAtoms) || promptValue(combination.commonNegativePrompt)}</dd>
        </dl>
        {slots.map((index) => {
          const section = sectionFor(combination, index);
          return <article className="variation-v2-structured-slot" key={`structured-slot-${index}`} aria-label={`Character slot ${index + 1}`}>
            <h4>Character slot {index + 1}</h4>
            <dl className="variation-v2-trace">
              <dt>Ordered positive atoms</dt>
              <dd>{atomSummary(section?.positiveAtoms) || promptValue(combination.slotPrompts[index])}</dd>
              <dt>Per-slot negative atoms</dt>
              <dd>{atomSummary(section?.negativeAtoms) || promptValue(combination.slotNegativePrompts?.[index])}</dd>
              <dt>Placement</dt>
              <dd>{placementSummary(section?.placement ?? combination.placements?.[index])}</dd>
            </dl>
          </article>;
        })}
      </div>
    </details>
    <details>
      <summary>Legacy flat display prompt</summary>
      <dl className="variation-v2-trace">
        <dt>Flat positive prompt</dt>
        <dd>{promptValue(combination.flatPositivePrompt ?? combination.positivePrompt)}</dd>
        <dt>Flat negative prompt</dt>
        <dd>{promptValue(combination.flatNegativePrompt ?? combination.negativePrompt)}</dd>
      </dl>
    </details>
    <details>
      <summary>Execution strategy / capability</summary>
      <dl className="variation-v2-trace">
        <dt>Strategy</dt>
        <dd>{combination.execution?.strategy ?? "Server-selected"}</dd>
        <dt>Capability status</dt>
        <dd>{combination.execution?.capabilityStatus ?? combination.execution?.status ?? "Unknown"}</dd>
        <dt>Capability</dt>
        <dd>{combination.execution?.capabilityId ?? "—"}</dd>
      </dl>
      {combination.execution?.issues?.length ? <ul aria-label="Capability issues">{combination.execution.issues.map((issue) => <li key={`${issue.code}:${issue.message}`}><strong>{issue.code}</strong>: {issue.message}{issue.action ? ` · ${issue.action}` : ""}</li>)}</ul> : <p className="form-hint">No capability issues reported by the server.</p>}
    </details>
    <details>
      <summary>Transform Rules ({combination.firedRules?.length ?? 0} fired)</summary>
      {combination.firedRules?.length ? <ul aria-label="Fired Transform Rules">{combination.firedRules.map((rule) => <li key={`${rule.ruleId}:${rule.slotIndex ?? "scene"}:${rule.priority}`}><strong>{rule.ruleId}</strong> · {rule.scope}{rule.slotIndex === undefined ? "" : ` · slot ${rule.slotIndex + 1}`} · {rule.action}{rule.reason ? ` · ${rule.reason}` : ""}</li>)}</ul> : <p className="form-hint">No Transform Rules fired.</p>}
    </details>
    <details>
      <summary>Rejections / backtracking</summary>
      <dl className="variation-v2-trace">
        <dt>Rejection summary</dt>
        <dd>{jsonSummary(combination.rejectionSummary)}</dd>
        <dt>Backtracking attempts</dt>
        <dd>{combination.backtrackingTraces?.length ?? 0}</dd>
      </dl>
      {combination.backtrackingTraces?.length ? <ul aria-label="Backtracking trace">{combination.backtrackingTraces.map((trace, index) => <li key={`${trace.stageId}:${trace.slotIndex ?? "common"}:${trace.attempt}:${index}`}>{trace.stageId}{trace.slotIndex === undefined ? "" : ` [${trace.slotIndex}]`} · attempt {trace.attempt} · {trace.reason}{trace.locked ? " · locked" : ""}</li>)}</ul> : <p className="form-hint">No backtracking rejection was recorded.</p>}
    </details>
    <details>
      <summary>Prompt provenance</summary>
      <dl className="variation-v2-trace">
        <dt>Renderer</dt>
        <dd>{combination.rendererTarget ?? combination.structured?.rendererTarget ?? "plain"} · {combination.rendererVersion ?? combination.structured?.rendererVersion ?? "unknown"}</dd>
        <dt>Pose frame identity</dt>
        <dd>{combination.poseFrameId ?? "—"}{combination.poseFrameChecksum ? ` · ${combination.poseFrameChecksum}` : ""}</dd>
        <dt>Combination checksum</dt>
        <dd>{combination.combinationChecksum ?? "—"}</dd>
        <dt>Compiled plan checksum</dt>
        <dd>{combination.compiledPlanChecksum ?? "—"}</dd>
        <dt>Contributions</dt>
        <dd>{combination.contributions?.length ?? 0}</dd>
      </dl>
      <ul aria-label="Component provenance">{combination.members.map((member) => <li key={`${member.stageId}:${member.slotIndex ?? "common"}`}><strong>{member.roleId}{member.slotIndex === undefined ? "" : ` [${member.slotIndex}]`}</strong> · {member.componentId} · {member.componentRevisionId}{member.componentChecksum ? ` · ${member.componentChecksum}` : ""}</li>)}</ul>
    </details>
    {frameCount !== undefined && frameCount > 1 && combination.poseFrameIndex !== undefined && <p className="form-hint" role="status">Pose frame {combination.poseFrameIndex + 1} of {frameCount} is pinned in this Preview.</p>}
    {canProjectSequence && frameCount !== undefined && frameCount > 1 && <button type="button" className="secondary-button" onClick={onCreateSequence} disabled={sequenceBusy}>{sequenceBusy ? "Creating Sequence…" : `Create Sequence (${frameCount} frames)`}</button>}
    {projectionUnavailable && <p className="form-error" role="alert">Multi-frame Sequence projection unavailable{combination.sequenceProjection?.reason ? `: ${combination.sequenceProjection.reason}` : "."}</p>}
  </section>;
}
