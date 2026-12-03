import { Field, Input, Select, Textarea } from "./StudioPrimitives";
import type { PromptComponent } from "./api/variationProgramTypes";

export interface StoryboardCharacterContextEditorProps {
  character: Record<string, unknown>;
  promptComponents?: PromptComponent[];
  onChange: (character: Record<string, unknown>) => void;
  disabled?: boolean;
}

const textValue = (character: Record<string, unknown>, key: string): string => typeof character[key] === "string" ? String(character[key]) : "";
const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};

function identityRefFor(character: Record<string, unknown>): Record<string, unknown> | undefined {
  if (Array.isArray(character.prompt_component_refs)) {
    const first = character.prompt_component_refs.find((value) => record(value).component_revision_id || record(value).componentRevisionId);
    if (first) return record(first);
  }
  const direct = record(character.prompt_component_ref);
  return direct.component_revision_id || direct.componentRevisionId ? direct : undefined;
}

function componentChoice(component: PromptComponent): string {
  return component.latestRevisionId;
}

function componentRef(component: PromptComponent): Record<string, unknown> {
  return {
    type: "prompt_component",
    component_id: component.componentId,
    component_revision_id: component.latestRevisionId,
    ...(component.roleId ? { role_id: component.roleId } : {}),
    ...(component.namespacePath ? { namespace_path: component.namespacePath } : {}),
    ...(component.latestRevision?.checksum ? { checksum: component.latestRevision.checksum } : {}),
    ...(component.latestRevision?.label || component.namespacePath ? { label: component.latestRevision?.label || component.namespacePath } : {}),
  };
}

function labelFor(component: PromptComponent): string {
  return component.latestRevision?.label || component.namespacePath || "Prompt Component";
}

export function StoryboardCharacterContextEditor({ character, promptComponents = [], onChange, disabled = false }: StoryboardCharacterContextEditorProps) {
  const updateText = (key: string, value: string) => onChange({ ...character, [key]: value });
  const identity = identityRefFor(character);
  const identityRevisionId = typeof identity?.component_revision_id === "string" ? identity.component_revision_id : typeof identity?.componentRevisionId === "string" ? identity.componentRevisionId : "";
  const selectedComponent = promptComponents.find((component) => component.latestRevisionId === identityRevisionId || component.componentId === identity?.component_id || component.componentId === identity?.componentId);

  const updateIdentity = (choice: string) => {
    const component = promptComponents.find((candidate) => componentChoice(candidate) === choice || candidate.componentId === choice);
    if (!component) {
      const next = { ...character };
      delete next.prompt_component_ref;
      delete next.prompt_component_refs;
      onChange(next);
      return;
    }
    const binding = componentRef(component);
    onChange({ ...character, prompt_component_ref: binding, prompt_component_refs: [binding] });
  };

  return <section className="storyboard-references storyboard-character-context" aria-labelledby="storyboard-character-context-title">
    <div className="storyboard-section-heading"><div><h2 id="storyboard-character-context-title">Character &amp; global context</h2><p>Reusable identity, style, outfit, and quality material stays here. Scenes receive only reviewed dynamic deltas.</p></div></div>
    <div className="storyboard-fields">
      <Field label="Character name"><Input aria-label="Storyboard character name" value={textValue(character, "name")} onChange={(event) => updateText("name", event.target.value)} disabled={disabled} /></Field>
      <Field label="Identity Prompt Component" hint={selectedComponent ? "Only the immutable component and revision identity is stored." : "Optional. Choose an existing identity; its source resolves at generation time."}><Select aria-label="Storyboard identity Prompt Component" value={selectedComponent?.latestRevisionId ?? identityRevisionId} onChange={(event) => updateIdentity(event.target.value)} disabled={disabled}><option value="">No identity binding</option>{promptComponents.map((component) => <option key={component.latestRevisionId} value={component.latestRevisionId}>{labelFor(component)}</option>)}</Select></Field>
      <Field label="Base identity tags"><Textarea aria-label="Storyboard character base tags" value={textValue(character, "positive_prompt")} onChange={(event) => updateText("positive_prompt", event.target.value)} rows={2} disabled={disabled} /></Field>
      <Field label="Character base negative"><Textarea aria-label="Storyboard character base negative" value={textValue(character, "negative_prompt")} onChange={(event) => updateText("negative_prompt", event.target.value)} rows={2} disabled={disabled} /></Field>
      <Field label="Global style"><Input aria-label="Storyboard global style" value={textValue(character, "global_style")} onChange={(event) => updateText("global_style", event.target.value)} disabled={disabled} /></Field>
      <Field label="Invariant outfit / common material"><Input aria-label="Storyboard invariant outfit" value={textValue(character, "outfit")} onChange={(event) => updateText("outfit", event.target.value)} disabled={disabled} /></Field>
      <Field label="Global quality constraints"><Input aria-label="Storyboard quality constraints" value={textValue(character, "quality_constraints")} onChange={(event) => updateText("quality_constraints", event.target.value)} disabled={disabled} /></Field>
    </div>
  </section>;
}

export default StoryboardCharacterContextEditor;
