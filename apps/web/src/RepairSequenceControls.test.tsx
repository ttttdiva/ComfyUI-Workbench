import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { RepairSequenceControls } from "./RepairSequenceControls";

describe("RepairSequenceControls", () => {
  it.each(["completed", "failed", "cancelled"] as const)("does not present %s as waiting for Focus Inpaint", (status) => {
    render(<RepairSequenceControls
      enabled
      onEnabledChange={vi.fn()}
      onCancel={vi.fn()}
      idempotencyKey="repair-sequence-terminal-001"
      snapshot={{
        schemaVersion: "1.0",
        status,
        sourceOutputVersionId: "outv_source12345",
        sourceAssetId: "ast_source12345",
        sourceChecksum: "a".repeat(64),
        maskAssetId: "ast_mask12345",
        maskChecksum: "b".repeat(64),
        errorMessage: status === "failed" ? "Focus generation failed." : undefined,
      }}
    />);
    expect(screen.queryByText(/Waiting for Focus Inpaint/)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Cancel sequence" })).not.toBeInTheDocument();
    if (status === "failed") expect(screen.getByRole("alert")).toHaveTextContent("Focus generation failed.");
  });

  it("keeps cancellation progress and retry visible after continuation is disabled", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    const props = { enabled: false, onEnabledChange: vi.fn(), onCancel, idempotencyKey: "repair-sequence-test-001", disabled: true };
    const view = render(<RepairSequenceControls {...props} cancellationPending />);
    expect(screen.getByText("Confirming repair sequence cancellation…")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel sequence" })).toBeDisabled();
    view.rerender(<RepairSequenceControls {...props} cancellationError="Cancellation could not be confirmed." />);
    expect(screen.getByRole("alert")).toHaveTextContent("Cancellation could not be confirmed.");
    await user.click(screen.getByRole("button", { name: "Cancel sequence" }));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("exports the selected neutral phrase through the natural-mask callback", async () => {
    const user = userEvent.setup();
    const onApply = vi.fn();
    render(
      <RepairSequenceControls
        sourceOutput={{ outputVersionId: "outv_source12345", assetId: "ast_source12345", checksum: "a".repeat(64) }}
        maskAssetId="ast_mask12345"
        maskChecksum={"b".repeat(64)}
        idempotencyKey="repair-sequence-test-001"
        enabled
        onEnabledChange={vi.fn()}
        onApplyMaskPreset={onApply}
        maskPresets={{
          schema: "repair-mask-presets/v1",
          available: true,
          reason: "ok",
          presets: [{ id: "neutral-area", label: "Neutral area", phrase: "a neutral repair area" }],
        }}
      />,
    );
    await user.selectOptions(screen.getByRole("combobox", { name: "Mask phrase preset" }), "neutral-area");
    expect(onApply).toHaveBeenCalledWith(
      "a neutral repair area",
      { id: "neutral-area", label: "Neutral area", phrase: "a neutral repair area" },
    );
  });

  it("shows an explicit resume action only for a failed persisted plan", async () => {
    const user = userEvent.setup();
    const onResume = vi.fn();
    render(
      <RepairSequenceControls
        sourceOutput={{ outputVersionId: "outv_source12345", assetId: "ast_source12345", checksum: "a".repeat(64) }}
        maskAssetId="ast_mask12345"
        maskChecksum={"b".repeat(64)}
        idempotencyKey="repair-sequence-test-001"
        enabled
        onEnabledChange={vi.fn()}
        onResume={onResume}
        resumeHelp={<span>Existing plan help</span>}
        snapshot={{ schemaVersion: "1.0", status: "failed", sourceOutputVersionId: "outv_source12345", sourceOutputId: "out_source12345", sourceAssetId: "ast_source12345", sourceChecksum: "a".repeat(64), maskAssetId: "ast_mask12345", maskChecksum: "b".repeat(64), bodyRepairPlanId: "brp_plan12345", errorMessage: "Repair sequence request failed (422)" }}
      />,
    );
    expect(screen.getByText("Repair sequence request failed (422)")).toBeInTheDocument();
    expect(screen.getByText("Existing plan help")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "修正を再開" }));
    expect(onResume).toHaveBeenCalledTimes(1);
  });
});
