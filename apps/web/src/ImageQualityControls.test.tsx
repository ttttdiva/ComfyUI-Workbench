import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageQualityControls } from "./ImageQualityControls";

const controls = [
  { id: "hires_enabled", label: "Latent Hires", type: "boolean" as const, defaultValue: false },
  { id: "hires_steps", label: "Hires steps", type: "number" as const, min: 1, max: 150, defaultValue: 12 },
  { id: "regional_local_refine_enabled", label: "Regional local refine", type: "boolean" as const, defaultValue: false },
  { id: "regional_local_refine_denoise", label: "Regional refine denoise", type: "number" as const, min: 0.05, max: 1, step: 0.05, defaultValue: 0.25 },
  { id: "controlnet_enabled", label: "Pose ControlNet", type: "boolean" as const, defaultValue: false },
  { id: "controlnet_preprocessor", label: "Pose preprocessor", type: "select" as const, options: [{ value: "none", label: "none" }, { value: "dwpose", label: "dwpose" }], defaultValue: "none" },
];

describe("ImageQualityControls", () => {
  it("keeps quality switches independent and shows dependent fields only when parent toggle is active", () => {
    const onChange = vi.fn();
    render(<ImageQualityControls controls={controls} values={{ hires_enabled: false, regional_local_refine_enabled: false, regional_local_refine_denoise: 0.25, controlnet_enabled: true, controlnet_preprocessor: "none" }} onChange={onChange} />);
    expect(screen.getByRole("checkbox", { name: "Latent Hires" })).not.toBeChecked();
    expect(screen.getByRole("switch", { name: "Regional local refine" })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Pose ControlNet" })).toBeChecked();
    // 依存する詳細は親toggleがONのものだけ表示される
    expect(screen.queryByRole("spinbutton", { name: "Hires steps" })).not.toBeInTheDocument();
    expect(screen.queryByRole("spinbutton", { name: "Regional refine denoise" })).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Pose preprocessor" })).toBeEnabled();

    // Summary displays active feature name
    expect(screen.getByText("Quality: Pose ControlNet")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("checkbox", { name: "Latent Hires" }));
    expect(onChange).toHaveBeenCalledWith("hires_enabled", true);
    fireEvent.click(screen.getByRole("switch", { name: "Regional local refine" }));
    expect(onChange).toHaveBeenCalledWith("regional_local_refine_enabled", true);
  });

  it("shows Quality: OFF on summary when no feature is active and does not fire onChange when toggling details", () => {
    const onChange = vi.fn();
    render(<ImageQualityControls controls={controls} values={{ hires_enabled: false, regional_local_refine_enabled: false, controlnet_enabled: false }} onChange={onChange} />);
    expect(screen.getByText("Quality: OFF")).toBeInTheDocument();

    const summary = document.querySelector("summary.image-quality-summary");
    expect(summary).not.toBeNull();
    fireEvent.click(summary!);
    expect(onChange).not.toHaveBeenCalled();
  });

  it("restores dependent values on OFF -> ON without losing previous values", () => {
    const { rerender } = render(<ImageQualityControls controls={controls} values={{ hires_enabled: true, hires_steps: 28 }} onChange={vi.fn()} />);
    expect(screen.getByRole("spinbutton", { name: "Hires steps" })).toHaveValue(28);

    // Turned OFF: dependent field hidden
    rerender(<ImageQualityControls controls={controls} values={{ hires_enabled: false, hires_steps: 28 }} onChange={vi.fn()} />);
    expect(screen.queryByRole("spinbutton", { name: "Hires steps" })).not.toBeInTheDocument();

    // Turned back ON: dependent field restored with previous value 28
    rerender(<ImageQualityControls controls={controls} values={{ hires_enabled: true, hires_steps: 28 }} onChange={vi.fn()} />);
    expect(screen.getByRole("spinbutton", { name: "Hires steps" })).toHaveValue(28);
  });

  it("honors control.defaultValue when evaluating active toggle and dependent detail", () => {
    const defaultOnControls = [
      { id: "hires_enabled", label: "Latent Hires", type: "boolean" as const, defaultValue: true },
      { id: "hires_steps", label: "Hires steps", type: "number" as const, min: 1, max: 150, defaultValue: 15 },
    ];
    render(<ImageQualityControls controls={defaultOnControls} values={{}} onChange={vi.fn()} />);
    expect(screen.getByRole("checkbox", { name: "Latent Hires" })).toBeChecked();
    expect(screen.getByText("Quality: Latent Hires")).toBeInTheDocument();
    expect(screen.getByRole("spinbutton", { name: "Hires steps" })).toHaveValue(15);
  });

  it("shows server availability without inventing a missing feature and disables unavailable toggles", () => {
    render(<ImageQualityControls controls={[{ id: "face_detailer_enabled", label: "Face detailer", type: "boolean", defaultValue: false, availability: { available: false, issues: ["model_missing"] } } as unknown as never]} values={{}} onChange={vi.fn()} />);
    expect(screen.getByRole("checkbox", { name: "Face detailer" })).toBeDisabled();
    expect(screen.getByText("model_missing")).toBeInTheDocument();
    expect(screen.getByText("Quality: OFF")).toBeInTheDocument();
  });

  it("keeps regional availability reasons visible and static guidance in InlineHelp", () => {
    const onChange = vi.fn();
    render(<ImageQualityControls controls={controls} values={{ regional_local_refine_enabled: false, regional_local_refine_denoise: 0.4 }} qualityAvailability={{ regional_local_refine: { feature: "regional_local_refine", available: false, issues: ["requires_two_or_three_slots_with_masks"] } }} onChange={onChange} />);
    const toggle = screen.getByRole("switch", { name: "Regional local refine" });
    expect(toggle).toBeDisabled();
    expect(screen.getByText("requires_two_or_three_slots_with_masks")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Regional local refine availabilityの説明" }));
    expect(screen.getByRole("dialog", { name: "Regional local refine availabilityの説明" })).toHaveTextContent("two or three character slots with masks");
  });

  it("keeps ControlNet reference warning visible even when details are closed", () => {
    render(<ImageQualityControls controls={controls} values={{ controlnet_enabled: true }} qualityGraph={{ available: false, reason: "Reference asset required for pose control" }} onChange={vi.fn()} />);
    expect(screen.getByText("Reference asset required for pose control")).toBeInTheDocument();
  });

  it("keeps the default-off explanation behind the existing inline help", () => {
    render(<ImageQualityControls controls={controls} values={{}} onChange={vi.fn()} />);
    expect(screen.queryByText("Independent switches are off by default and persist with this Create draft.")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Quality passesの説明" }));
    expect(screen.getByText("Independent switches are off by default and persist with this Create draft.")).toBeInTheDocument();
  });

  it("separates requested ON and available states: shows (利用不可) on summary, keeps external warning, shows disabled child fields, and prohibits auto-reset", () => {
    const onChange = vi.fn();
    render(
      <ImageQualityControls
        controls={controls}
        values={{ hires_enabled: true, hires_steps: 20 }}
        qualityAvailability={{ hires: { feature: "hires", available: false, issues: ["upscale_model_missing"] } }}
        onChange={onChange}
      />,
    );

    // Summary displays requested toggle with (利用不可) instead of falsely reporting Quality: OFF
    expect(screen.getByText("Quality: Latent Hires (利用不可)")).toBeInTheDocument();
    expect(screen.queryByText("Quality: OFF")).not.toBeInTheDocument();

    // Reason remains visible outside details as an external warning
    expect(screen.getByText(/Latent Hires: upscale_model_missing/)).toBeInTheDocument();

    // Dependent child field remains visible because requested ON, but is disabled because unavailable
    const stepsInput = screen.getByRole("spinbutton", { name: "Hires steps" });
    expect(stepsInput).toBeInTheDocument();
    expect(stepsInput).toBeDisabled();
    expect(stepsInput).toHaveValue(20);

    // No auto-reset occurred
    expect(onChange).not.toHaveBeenCalled();
  });

  it("keeps external warning for both availability=false and missing reference when ControlNet is requested ON", () => {
    render(
      <ImageQualityControls
        controls={controls}
        values={{ controlnet_enabled: true }}
        qualityAvailability={{ controlnet: { feature: "controlnet", available: false, reason: "controlnet_weights_missing" } }}
        qualityGraph={{ available: false, reason: "Reference asset required for pose control" }}
        onChange={vi.fn()}
      />,
    );

    // Summary shows ControlNet as requested but unavailable
    expect(screen.getByText("Quality: Pose ControlNet (利用不可)")).toBeInTheDocument();

    // Both the feature availability reason and reference graph missing warning remain visible outside details
    expect(screen.getByText(/Pose ControlNet: controlnet_weights_missing/)).toBeInTheDocument();
    expect(screen.getByText("Reference asset required for pose control")).toBeInTheDocument();
  });
});
