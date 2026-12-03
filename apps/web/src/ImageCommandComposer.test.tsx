import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import * as React from "react";
import { ImageCommandComposer } from "./ImageCommandComposer";
import type { ImageCommandCandidate } from "./ImageCommandComposer";
import type { ImageCommandDraft } from "./imageCommandComposer";

const candidate = (roleId: ImageCommandCandidate["roleId"], id: string, label: string, partySizes?: number[]): ImageCommandCandidate => ({
  roleId,
  componentId: `vpc_${id}`,
  componentRevisionId: `vpcr_${id}_r1`,
  label,
  namespacePath: `${roleId ?? "generic"}/test/${id}`,
  partySizes,
});

const fixtures: ImageCommandCandidate[] = [
  candidate("character", "alice", "Alice"),
  candidate("character", "bob", "Bob"),
  candidate("pose", "doorway", "Doorway interaction", [2]),
  candidate("pose", "portrait", "Portrait standing", [1]),
  candidate("situation", "changing", "Changing-room interruption"),
  candidate("composition", "two-shot", "Doorway two-shot"),
];

function Harness({ onAction, candidates = fixtures }: { onAction?: (value: unknown) => void; candidates?: ImageCommandCandidate[] }) {
  const [prompt, setPrompt] = React.useState("masterpiece, ");
  const [draft, setDraft] = React.useState<ImageCommandDraft>({ partySize: 1, directives: [] });
  return <ImageCommandComposer positivePrompt={prompt} setPositivePrompt={setPrompt} draft={draft} setDraft={setDraft} candidates={candidates} onCommandAction={onAction} onFocusNegative={onAction ? () => onAction("negative-focus") : undefined} onFocusPositive={onAction ? () => onAction("positive-focus") : undefined} />;
}

describe("ImageCommandComposer", () => {
  it("keeps manual text and commits /party 2 with keyboard only", async () => {
    const user = userEvent.setup();
    const onAction = vi.fn();
    render(<Harness onAction={onAction} />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.click(input);
    await user.type(input, "/party 2");
    expect(screen.getByRole("listbox")).toBeInTheDocument();
    await user.keyboard("{Enter}");
    expect(input).toHaveValue("masterpiece, ");
    expect(screen.getByText("Party: 2")).toBeInTheDocument();
    expect(screen.queryByText(/2 people/)).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "Positive prompt" })).toHaveAttribute("aria-expanded", "false");
  });

  it("does not restore an old caret over input typed before the animation frame", async () => {
    const user = userEvent.setup(); const frames: FrameRequestCallback[] = [];
    const raf = vi.spyOn(window, "requestAnimationFrame").mockImplementation(callback => { frames.push(callback); return frames.length; });
    try {
      render(<Harness />);
      const input = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Positive prompt" });
      await user.type(input, "/party 2"); await user.keyboard("{Enter}");
      expect(frames.length).toBeGreaterThan(0);
      const next = "masterpiece, /composition";
      fireEvent.change(input, { target: { value: next, selectionStart: next.length, selectionEnd: next.length } });
      React.act(() => frames.forEach(callback => callback(0)));
      expect(input.selectionStart).toBe(next.length);
      expect(input).toHaveValue(next);
    } finally { raf.mockRestore(); }
  });

  it("selects slot-aware characters, compatible pose, situation and composition", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.click(input);
    await user.type(input, "/party 2");
    await user.keyboard("{Enter}");
    await user.type(input, "/character");
    await user.keyboard("{Enter}");
    await user.type(input, "Alice");
    await user.keyboard("{Enter}");
    await user.type(input, "/character");
    await user.keyboard("{Enter}");
    await user.type(input, "Bob");
    await user.keyboard("{Enter}");
    await user.type(input, "/pose");
    expect(screen.queryByText("Portrait standing")).not.toBeInTheDocument();
    await user.keyboard("{Enter}");
    await user.type(input, "/situation");
    await user.keyboard("{Enter}");
    await user.type(input, "/composition");
    await user.keyboard("{Enter}");
    expect(screen.getByText("Character 1: Alice")).toBeInTheDocument();
    expect(screen.getByText("Character 2: Bob")).toBeInTheDocument();
    expect(screen.getByText("Pose: Doorway interaction")).toBeInTheDocument();
    expect(screen.getByText("Situation: Changing-room interruption")).toBeInTheDocument();
    expect(screen.getByText("Composition: Doorway two-shot")).toBeInTheDocument();
    expect(input).toHaveValue("masterpiece, ");
    expect(input).toHaveFocus();
  });

  it("supports mouse selection, replacement and accessible chip removal", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.type(input, "/character Alice");
    await user.click(screen.getByRole("option", { name: /Alice/ }));
    expect(screen.getByText("Character: Alice")).toBeInTheDocument();
    await user.type(input, "/character Bob");
    await user.click(screen.getByRole("option", { name: /Bob/ }));
    expect(screen.queryByText("Character: Alice")).not.toBeInTheDocument();
    expect(screen.getByText("Character: Bob")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Remove Character: Bob/i }));
    expect(screen.queryByText("Character: Bob")).not.toBeInTheDocument();
  });

  it("Escape closes without deleting the active query and respects IME Enter", async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.type(input, "/character Ali");
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    expect(input).toHaveValue("masterpiece, /character Ali");
    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: "Enter", keyCode: 229, isComposing: true });
    expect(input).toHaveValue("masterpiece, /character Ali");
    fireEvent.compositionEnd(input);
    expect(screen.getByRole("listbox")).toBeInTheDocument();
  });

  it("routes focus commands and handles empty/service-unavailable candidate lists", async () => {
    const user = userEvent.setup();
    const onAction = vi.fn();
    render(<Harness onAction={onAction} candidates={[]} />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.type(input, "/negative");
    await user.keyboard("{Enter}");
    expect(onAction).toHaveBeenCalledWith("negative-focus");
    await user.type(input, "/character");
    expect(screen.getByRole("status")).toHaveTextContent(/No command options|No .*match/i);

    const unavailable = render(<ImageCommandComposer positivePrompt="/character" candidates={[]} serviceUnavailable="Prompt Component service is offline" />);
    expect(within(unavailable.container).getByRole("status")).toHaveTextContent(/offline/);
  });

  it("filters /snippet to active fragments and keeps only opaque identity in the draft", async () => {
    const user = userEvent.setup();
    const setDraft = vi.fn();
    const candidates: ImageCommandCandidate[] = [
      candidate("character", "role", "Role component"),
      { ...candidate(undefined, "fragment", "Reusable fragment"), componentKind: "fragment" },
      { ...candidate(undefined, "archived-fragment", "Archived fragment"), componentKind: "fragment", status: "archived" },
    ];
    render(<ImageCommandComposer draft={{ partySize: 1, directives: [] }} onDraftChange={setDraft} candidates={candidates} />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.type(input, "/snippet");
    expect(screen.getByRole("option", { name: /Reusable fragment/ })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Role component/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: /Archived fragment/ })).not.toBeInTheDocument();
    await user.keyboard("{Enter}");
    expect(setDraft).toHaveBeenCalledWith(expect.objectContaining({ fragments: [expect.objectContaining({ componentId: "vpc_fragment", componentRevisionId: "vpcr_fragment_r1" })] }));
    expect(input).toHaveValue("");
  });

  it("keeps Ctrl+Enter generate and does not paste candidate text into the prompt", async () => {
    const user = userEvent.setup();
    const onGenerate = vi.fn();
    render(<ImageCommandComposer positivePrompt="masterpiece, " candidates={fixtures} onGenerate={onGenerate} />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.click(input);
    await user.keyboard("{Control>}{Enter}{/Control}");
    expect(onGenerate).toHaveBeenCalledTimes(1);
    expect(input).toHaveAttribute("aria-keyshortcuts", expect.stringMatching(/Control\+J/));
    expect(input).toHaveAttribute("data-studio-shortcut-target", "prompt");
  });

  it("provides preset options through parent callbacks without writing preset text into the prompt", async () => {
    const user = userEvent.setup();
    const onPresetSelect = vi.fn();
    const onCommandAction = vi.fn();
    render(<ImageCommandComposer presetOptions={[{ id: "preset-1", label: "Portrait defaults", description: "Saved image settings" }]} onPresetSelect={onPresetSelect} onCommandAction={onCommandAction} />);
    const input = screen.getByRole("textbox", { name: "Positive prompt" });
    await user.type(input, "/preset");
    await user.keyboard("{Enter}");
    expect(onPresetSelect).toHaveBeenCalledWith(expect.objectContaining({ id: "preset-1" }));
    expect(onCommandAction).toHaveBeenCalledWith(expect.objectContaining({ command: "preset", value: expect.objectContaining({ id: "preset-1" }) }));
    expect(input).toHaveValue("");
  });
});

it("外部からの一時的な本文復元では素材 binding を削除せず、本文編集時に削除する", async () => {
  function RestoreHarness() {
    const [value, setValue] = React.useState("");
    const [bindings, setBindings] = React.useState<import("./MaterialMentionTextarea").MaterialBinding[]>([]);
    return <><ImageCommandComposer positivePrompt={value} setPositivePrompt={setValue} materialBindings={bindings} onMaterialBindingsChange={setBindings} searchMentions={async () => [{ componentId: "vpc_mina", latestRevisionId: "vpcr_mina", checksum: "a".repeat(64), handle: "ミナ", label: "ミナ", materialCategory: "character" }]} /><button onClick={() => setValue("旧文")}>旧値を復元</button><button onClick={() => setValue("@ミナ 踊る")}>保存値を復元</button><output data-testid="pins">{JSON.stringify(bindings)}</output></>;
  }
  const user = userEvent.setup();
  render(<RestoreHarness />);
  const input = screen.getByRole("textbox", { name: "Positive prompt" });
  await user.type(input, "@ミ");
  await screen.findByRole("option", { name: /ミナ/ });
  await user.keyboard("{Enter}");
  await user.click(screen.getByRole("button", { name: "旧値を復元" }));
  await user.click(screen.getByRole("button", { name: "保存値を復元" }));
  expect(screen.getByTestId("pins")).toHaveTextContent('"component_revision_id":"vpcr_mina"');
  await user.clear(input);
  expect(screen.getByTestId("pins")).toHaveTextContent("[]");
});
