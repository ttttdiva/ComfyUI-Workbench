import { useLocale } from "./i18n";
import type { ReactNode } from "react";
import {
  type RepairMaskPreset,
  type RepairMaskPresetCatalog,
  type RepairSequenceSnapshot,
} from "./api/repairSequenceClient";
import { Button } from "./StudioPrimitives";

export interface RepairSequenceSource {
  outputVersionId: string;
  assetId: string;
  checksum: string;
}

export type RepairMaskPresetApplyCallback = (phrase: string, preset: RepairMaskPreset) => void;

export interface RepairSequenceControlsProps {
  sourceOutput?: RepairSequenceSource;
  maskAssetId?: string;
  maskChecksum?: string;
  idempotencyKey: string;
  focusOutputVersionId?: string;
  enabled: boolean;
  onEnabledChange: (enabled: boolean) => void;
  onCancel?: () => void | Promise<void>;
  onResume?: () => void | Promise<void>;
  resumeHelp?: ReactNode;
  resumeBusy?: boolean;
  maskPresets?: RepairMaskPresetCatalog;
  onApplyMaskPreset?: RepairMaskPresetApplyCallback;
  help?: ReactNode;
  snapshot?: RepairSequenceSnapshot;
  disabled?: boolean;
  error?: string;
  cancellationPending?: boolean;
  cancellationError?: string;
}

function statusLabel(status: RepairSequenceSnapshot["status"] | undefined): string {
  switch (status) {
    case "focus_prepare": return "Preparing Focus Inpaint";
    case "focus_generation": return "Focus Inpaint is running";
    case "focus_composite": return "Saving the focused result";
    case "body_repair": return "Body Repair is starting";
    case "completed": return "Repair sequence complete";
    case "failed": return "Repair sequence needs attention";
    case "cancelled": return "Repair sequence cancelled";
    default: return "Focus Inpaint → Body Repair";
  }
}

function active(status: RepairSequenceSnapshot["status"] | undefined): boolean {
  return status === "focus_prepare"
    || status === "focus_generation"
    || status === "focus_composite"
    || status === "body_repair";
}

/**
 * Small integration control for the existing Composer focus workflow.
 * Generation, compositing, and Body Repair execution remain owned by the
 * caller; this component only renders the opt-in and durable status props.
 */
export function RepairSequenceControls({
  sourceOutput,
  maskAssetId,
  maskChecksum,
  idempotencyKey,
  focusOutputVersionId,
  enabled,
  onEnabledChange,
  onCancel,
  onResume,
  resumeHelp,
  resumeBusy = false,
  maskPresets,
  onApplyMaskPreset,
  help,
  snapshot,
  disabled = false,
  error,
  cancellationPending = false,
  cancellationError,
}: RepairSequenceControlsProps) {
  const waitingForFocus = !focusOutputVersionId && (!snapshot || active(snapshot.status));
  const unavailable = !sourceOutput || !maskAssetId || !maskChecksum || idempotencyKey.length < 8;
  const message = error ?? snapshot?.errorMessage;

  const { t } = useLocale();
  return (
    <section className="repair-sequence-controls" aria-label="Focus Inpaint and Body Repair">
      <label>
        <input
          type="checkbox"
          checked={enabled}
          disabled={disabled || cancellationPending || Boolean(cancellationError)}
          onChange={(event) => onEnabledChange(event.target.checked)}
        />
        {t("image.repairContinue", "Continue with Body Repair after Focus Inpaint")}
      </label>
      {help}
      {cancellationPending && <div role="status" aria-live="polite">Confirming repair sequence cancellation…</div>}
      {!enabled && !cancellationPending && !cancellationError && snapshot?.status === "cancelled"
        && <div className="repair-sequence-status" role="status">{statusLabel(snapshot.status)}</div>}
      {cancellationError && <p className="form-error" role="alert">{cancellationError}</p>}
      {(cancellationPending || cancellationError) && onCancel && <button
        type="button"
        className="secondary-button tiny"
        disabled={cancellationPending}
        onClick={() => void onCancel()}
      >Cancel sequence</button>}
      {enabled && !cancellationPending && !cancellationError && <>
        {maskPresets && <label className="repair-sequence-mask-preset">
          Mask phrase preset
          <select
            aria-label="Mask phrase preset"
            defaultValue=""
            disabled={!maskPresets.available || !onApplyMaskPreset}
            onChange={(event) => {
              const preset = maskPresets.presets.find((item) => item.id === event.target.value);
              if (preset) onApplyMaskPreset?.(preset.phrase, preset);
              event.currentTarget.value = "";
            }}
          >
            <option value="">Choose a phrase</option>
            {maskPresets.presets.map((preset) => <option key={preset.id} value={preset.id}>{preset.label}</option>)}
          </select>
          {!maskPresets.available && <span className="form-hint" role="status">Mask phrase presets unavailable ({maskPresets.reason}).</span>}
        </label>}
        <div className="repair-sequence-status" role="status" aria-live="polite">
          {statusLabel(snapshot?.status)}
          {waitingForFocus && <span> · Waiting for Focus Inpaint</span>}
        </div>
        {message && <p className="form-error" role="alert">{message}</p>}
        {unavailable && <p className="form-hint">Choose a succeeded image output and upload a mask to enable the continuation.</p>}
        {snapshot?.status === "failed" && snapshot.bodyRepairPlanId && onResume && <div className="repair-sequence-resume"><Button
          variant="secondary"
          onClick={() => void onResume()}
          loading={resumeBusy}
          disabled={disabled}
        >
          {resumeBusy ? "再開中…" : "修正を再開"}
        </Button>{resumeHelp}</div>}
        {active(snapshot?.status) && onCancel && <button
          type="button"
          className="secondary-button tiny"
          onClick={() => void onCancel()}
        >
          Cancel sequence
        </button>}
      </>}
    </section>
  );
}

export default RepairSequenceControls;
