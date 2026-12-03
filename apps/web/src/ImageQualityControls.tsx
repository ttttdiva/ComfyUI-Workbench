import type { ImageControlSpec, ImageQualityAvailability } from "./api/imageGenerationTypes";
import { NumberInput, SelectMenu, Switch } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import "./ImageQualityControls.css";

export const IMAGE_QUALITY_CONTROL_IDS = new Set([
  "hires_enabled",
  "hires_scale_by",
  "hires_upscale_method",
  "hires_steps",
  "hires_cfg",
  "hires_sampler_name",
  "hires_scheduler",
  "hires_denoise",
  "regional_local_refine_enabled",
  "regional_local_refine_denoise",
  "face_detailer_enabled",
  "hand_detailer_enabled",
  "controlnet_enabled",
  "controlnet_model_id",
  "controlnet_preprocessor",
  "controlnet_strength",
  "controlnet_start_percent",
  "controlnet_end_percent",
  "auto_mosaic_enabled",
]);

type Scalar = string | number | boolean;

export interface ImageQualityControlsProps {
  controls: readonly ImageControlSpec[];
  values: Record<string, Scalar>;
  onChange: (id: string, value: Scalar) => void;
  disabled?: boolean;
  mediaFirst?: boolean;
  /** Optional server projection for the pose/structure reference binding. */
  qualityGraph?: { available?: boolean; referenceRole?: string; referenceAssetId?: string; reason?: string };
  /** Selection-level snake_case quality_availability projection. */
  qualityAvailability?: Readonly<Record<string, ImageQualityAvailability>>;
}

const TOGGLE_IDS = new Set(["hires_enabled", "regional_local_refine_enabled", "controlnet_enabled", "face_detailer_enabled", "hand_detailer_enabled", "auto_mosaic_enabled"]);
const DEPENDENCY: Record<string, string> = {
  hires_scale_by: "hires_enabled",
  hires_upscale_method: "hires_enabled",
  hires_steps: "hires_enabled",
  hires_cfg: "hires_enabled",
  hires_sampler_name: "hires_enabled",
  hires_scheduler: "hires_enabled",
  hires_denoise: "hires_enabled",
  regional_local_refine_denoise: "regional_local_refine_enabled",
  controlnet_model_id: "controlnet_enabled",
  controlnet_preprocessor: "controlnet_enabled",
  controlnet_strength: "controlnet_enabled",
  controlnet_start_percent: "controlnet_enabled",
  controlnet_end_percent: "controlnet_enabled",
};

function availabilityOf(control: ImageControlSpec, qualityAvailability?: Readonly<Record<string, ImageQualityAvailability>>): { available: boolean; issues: string[] } {
  const source = control as ImageControlSpec & Record<string, unknown>;
  const raw = source.availability ?? source.qualityAvailability;
  const feature = control.id.startsWith("hires_") ? "hires"
    : control.id.startsWith("regional_local_refine_") ? "regional_local_refine"
    : control.id.startsWith("face_detailer_") ? "face_detailer"
      : control.id.startsWith("hand_detailer_") ? "hand_detailer"
        : control.id.startsWith("controlnet_") ? "controlnet"
          : undefined;
  const rawObject = raw && typeof raw === "object" && !Array.isArray(raw) ? raw as Record<string, unknown> : undefined;
  const rawFeature = typeof rawObject?.feature === "string" ? rawObject.feature : undefined;
  const quality = qualityAvailability?.[control.id]
    ?? (feature ? qualityAvailability?.[feature] : undefined)
    ?? (rawFeature ? qualityAvailability?.[rawFeature] : undefined);
  if (quality) return { available: quality.available && control.enabled !== false, issues: [...(quality.issues ?? []), ...(quality.reason ? [quality.reason] : [])] };
  if (!raw || typeof raw !== "object") return { available: control.enabled !== false, issues: [] };
  const value = raw as { available?: unknown; issues?: unknown };
  return {
    available: value.available !== false && control.enabled !== false,
    issues: Array.isArray(value.issues) ? value.issues.map((item) => typeof item === "string" ? item : typeof item === "object" && item ? String((item as { message?: unknown }).message ?? "") : "").filter(Boolean) : [],
  };
}

function labelFor(control: ImageControlSpec): string {
  return control.label || control.id.replace(/_/g, " ");
}

function isRegionalRefine(control: ImageControlSpec): boolean {
  return control.id === "regional_local_refine_enabled" || control.id === "regional_local_refine_denoise";
}

function regionalRefineHelp(control: ImageControlSpec) {
  const label = labelFor(control);
  return <InlineHelp label={`${label} availability`}>
    <strong>{label}</strong>
    <p>Requires two or three character slots with masks from the selected image semantics.</p>
    {control.description && <p>{control.description}</p>}
  </InlineHelp>;
}

function controlValue(control: ImageControlSpec, value: Scalar | undefined): Scalar {
  if (value === undefined && control.id === "hires_cfg") return "";
  return value ?? control.defaultValue ?? (control.type === "boolean" ? false : control.type === "number" || control.type === "range" ? 0 : "");
}

function QualityField({ control, value, disabled, mediaFirst, qualityAvailability, parentAvailable = true, onChange }: { control: ImageControlSpec; value: Scalar; disabled: boolean; mediaFirst: boolean; qualityAvailability?: Readonly<Record<string, ImageQualityAvailability>>; parentAvailable?: boolean; onChange: (value: Scalar) => void }) {
  const availability = availabilityOf(control, qualityAvailability);
  const unavailable = !availability.available || !parentAvailable;
  const locked = disabled || unavailable;
  if (control.type === "boolean") {
    if (isRegionalRefine(control)) return <div className="image-quality-toggle"><Switch label={labelFor(control)} aria-label={labelFor(control)} checked={value === true || value === "true"} disabled={locked} onCheckedChange={onChange} />{regionalRefineHelp(control)}{unavailable && <small>{availability.issues[0] ?? "Unavailable"}</small>}</div>;
    return <label className="checkbox-label image-quality-toggle"><input className="studio-checkbox" type="checkbox" aria-label={labelFor(control)} checked={value === true || value === "true"} disabled={locked} onChange={(event) => onChange(event.target.checked)} /><span>{labelFor(control)}</span>{unavailable && <small>{availability.issues[0] ?? "Unavailable"}</small>}</label>;
  }
  if (control.type === "select") return <label className="image-quality-field" htmlFor={`quality-control-${control.id}`}><span>{labelFor(control)}</span>{mediaFirst ? <SelectMenu id={`quality-control-${control.id}`} ariaLabel={labelFor(control)} value={String(value)} placeholder={`Select ${labelFor(control)}`} disabled={locked} options={(control.options ?? []).map((option) => ({ value: option.value, label: option.label, disabled: option.enabled === false }))} onValueChange={(nextValue) => onChange(nextValue)} /> : <select id={`quality-control-${control.id}`} className="studio-select" value={String(value)} disabled={locked} onChange={(event) => onChange(event.target.value)}><option value="" disabled>Select {labelFor(control)}</option>{(control.options ?? []).map((option) => <option key={option.value} value={option.value} disabled={option.enabled === false}>{option.label}</option>)}</select>}</label>;
  if (isRegionalRefine(control)) return <label className="image-quality-field" htmlFor={`quality-control-${control.id}`}><span>{labelFor(control)}</span><NumberInput id={`quality-control-${control.id}`} aria-label={labelFor(control)} min={control.min} max={control.max} step={control.step} value={String(value)} disabled={locked} onChange={(event) => onChange(Number(event.target.value))} />{unavailable && <small>{availability.issues[0] ?? "Unavailable"}</small>}</label>;
  return <label className="image-quality-field" htmlFor={`quality-control-${control.id}`}><span>{labelFor(control)}</span><input id={`quality-control-${control.id}`} className="studio-number-input" type="number" min={control.min} max={control.max} step={control.step} value={String(value)} disabled={locked} onChange={(event) => onChange(Number(event.target.value))} /></label>;
}

function isControlRequested(control: ImageControlSpec, value: Scalar | undefined): boolean {
  const val = controlValue(control, value);
  return val === true || val === "true";
}

export function ImageQualityControls({ controls, values, onChange, disabled = false, mediaFirst = false, qualityGraph, qualityAvailability }: ImageQualityControlsProps) {
  const quality = controls.filter((control) => IMAGE_QUALITY_CONTROL_IDS.has(control.id));
  if (!quality.length) return null;
  const toggles = quality.filter((control) => TOGGLE_IDS.has(control.id));
  const detail = quality.filter((control) => !TOGGLE_IDS.has(control.id));

  const requestedToggles = toggles.filter((control) => isControlRequested(control, values[control.id]));
  const summaryItems = requestedToggles.map((control) => {
    const avail = availabilityOf(control, qualityAvailability);
    if (!avail.available) {
      return `${labelFor(control)} (利用不可)`;
    }
    return labelFor(control);
  });
  const summaryStatus = requestedToggles.length === 0
    ? "Quality: OFF"
    : `Quality: ${summaryItems.join(", ")}`;

  const hasUnavailableRequested = requestedToggles.some((control) => !availabilityOf(control, qualityAvailability).available);
  const summaryBadgeClass = requestedToggles.length === 0
    ? "status-badge quiet"
    : hasUnavailableRequested
      ? "status-badge warning"
      : "status-badge ready";

  const controlnetToggle = toggles.find((control) => control.id === "controlnet_enabled");
  const isControlNetRequested = controlnetToggle ? isControlRequested(controlnetToggle, values.controlnet_enabled) : false;

  const visibleDetails = detail.filter((control) => {
    const dependencyId = DEPENDENCY[control.id];
    if (!dependencyId) return true;
    const parent = toggles.find((item) => item.id === dependencyId);
    return parent ? isControlRequested(parent, values[parent.id]) : false;
  });

  const unavailableIssues = requestedToggles
    .map((control) => {
      const avail = availabilityOf(control, qualityAvailability);
      if (avail.available) return null;
      const reason = avail.issues[0] ?? `${labelFor(control)} は現在のモデルやワークフローで利用できません。`;
      return { id: control.id, label: labelFor(control), reason };
    })
    .filter((item): item is { id: string; label: string; reason: string } => item !== null);

  return <section className="image-quality-controls" aria-label="Image quality controls">
    <details className="image-quality-details">
      <summary className="image-quality-summary">
        <div className="image-quality-summary-header">
          <span className="field-label">Quality passes <InlineHelp label="Quality passes"><p>Independent switches are off by default and persist with this Create draft.</p></InlineHelp></span>
          <span className={summaryBadgeClass}>{summaryStatus}</span>
        </div>
      </summary>
      <div className="image-quality-body">
        <div className="image-quality-toggles">{toggles.map((control) => <QualityField key={control.id} control={control} value={controlValue(control, values[control.id])} mediaFirst={mediaFirst} qualityAvailability={qualityAvailability} disabled={disabled} onChange={(value) => onChange(control.id, value)} />)}</div>
        {visibleDetails.length > 0 && <div className="image-quality-detail-fields">{visibleDetails.map((control) => {
          const dependencyId = DEPENDENCY[control.id];
          const parent = dependencyId ? toggles.find((item) => item.id === dependencyId) : undefined;
          const parentAvailable = parent ? availabilityOf(parent, qualityAvailability).available : true;
          return <QualityField key={control.id} control={control} value={controlValue(control, values[control.id])} mediaFirst={mediaFirst} qualityAvailability={qualityAvailability} parentAvailable={parentAvailable} disabled={disabled} onChange={(value) => onChange(control.id, value)} />;
        })}</div>}
      </div>
    </details>
    {unavailableIssues.map((item) => (
      <p className="form-hint image-quality-warning" role="status" key={item.id}>
        {item.label}: {item.reason}
      </p>
    ))}
    {isControlNetRequested && qualityGraph?.available === false && <p className="form-hint" role="status">{qualityGraph.reason ?? "Pose / structure reference is unavailable."}</p>}
    {qualityGraph?.referenceAssetId && <p className="form-hint" role="status">{qualityGraph.referenceRole ?? "Pose / structure"} reference bound to the selected asset.</p>}
  </section>;
}

export default ImageQualityControls;

