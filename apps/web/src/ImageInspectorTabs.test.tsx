import { useState } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ImageInspectorTabs, type ImageInspectorTab } from "./ImageInspectorTabs";

function Inspector() {
  const [value, setValue] = useState<ImageInspectorTab>("model");
  return <><ImageInspectorTabs value={value} onChange={setValue} /><output>{value}</output></>;
}

describe("ImageInspectorTabs", () => {
  it("switches on click and exposes one selected keyboard stop", async () => {
    render(<Inspector />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("tab", { name: "設定" }));
    expect(screen.getByRole("tab", { name: "設定" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("tab", { name: "設定" })).toHaveAttribute("aria-controls", "image-inspector-panel-settings");
    expect(screen.getByRole("tab", { name: "プロンプト" })).toHaveAttribute("tabindex", "-1");
    expect(screen.getByRole("status")).toHaveTextContent("settings");
  });

  it("moves selection and focus with arrow, Home and End keys without focusing form fields", async () => {
    render(<Inspector />);
    const user = userEvent.setup();
    screen.getByRole("tab", { name: "プロンプト" }).focus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "設定" })).toHaveFocus();
    await user.keyboard("{End}");
    expect(screen.getByRole("tab", { name: "プリセット" })).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(screen.getByRole("tab", { name: "プロンプト" })).toHaveFocus();
    await user.keyboard("{ArrowLeft}");
    expect(screen.getByRole("tab", { name: "プリセット" })).toHaveFocus();
    await user.keyboard("{Home}");
    expect(screen.getByRole("tab", { name: "プロンプト" })).toHaveFocus();
    expect(screen.getByRole("status")).toHaveTextContent("model");
  });
});
