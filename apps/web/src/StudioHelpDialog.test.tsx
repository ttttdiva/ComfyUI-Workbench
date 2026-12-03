import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import StudioHelpDialog, { STUDIO_HELP_TOPICS, normalizeStudioHelpTopic } from "./StudioHelpDialog";
import { getShortcutHelpSections } from "./studioKeyboardShortcuts";
import helpStyles from "./styles.css?raw";

const STABLE_HELP_TOPICS = [
  { id: "quick-start", label: "Quick Start", description: "アイデアから生成画像までの最短経路です。" },
  { id: "create-generate", label: "Create / Generate", description: "生成を実行する前に埋める項目です。" },
  { id: "slash-commands", label: "Slash Commands", description: "Prompt 起点の command palette と alias です。" },
  { id: "generation-presets", label: "Generation Presets", description: "再利用できる prompt、model、generation settings です。" },
  { id: "prompt-library", label: "Prompt Library", description: "再利用できる Character、Pose、Situation、Snippet のパーツです。" },
  { id: "library-history", label: "Library / History", description: "出力、asset、Queue の進捗、History がある場所です。" },
  { id: "keyboard-shortcuts", label: "Keyboard Shortcuts", description: "Registry に基づく navigation と generation のショートカットです。" },
] as const;

describe("StudioHelpDialog", () => {
  it("renders the seven discoverability sections", () => {
    render(<StudioHelpDialog open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    expect(STUDIO_HELP_TOPICS).toHaveLength(7);
    for (const topic of STUDIO_HELP_TOPICS) {
      expect(within(dialog).getByRole("heading", { name: topic.label })).toBeInTheDocument();
      expect(within(dialog).getByRole("tab", { name: topic.label })).toBeInTheDocument();
    }
    expect(within(dialog).getByText("/character")).toBeInTheDocument();
    expect(within(dialog).getByText("Generation Preset")).toBeInTheDocument();
    expect(within(dialog).getAllByText("Prompt Library").length).toBeGreaterThan(0);
  });

  it("projects keyboard entries from the shortcut registry", () => {
    render(<StudioHelpDialog open view="create" createSubtab="compose" onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    const keyboardTab = within(dialog).getByRole("tab", { name: "Keyboard Shortcuts" });
    fireEvent.click(keyboardTab);
    const expected = getShortcutHelpSections({ view: "create", createSubtab: "compose" })
      .flatMap((section) => section.shortcuts)
      .map((shortcut) => shortcut.shortcut);
    for (const shortcut of expected) expect(within(dialog).getAllByText(shortcut).length).toBeGreaterThan(0);
    expect(within(dialog).getByRole("heading", { name: "Keyboard Shortcuts" }).closest("section")).toHaveAttribute("data-active", "true");
  });

  it("accepts a slash-command deep link and notifies topic changes", () => {
    const onTopicChange = vi.fn();
    render(<StudioHelpDialog open topic="slash" onTopicChange={onTopicChange} onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    expect(within(dialog).getByRole("tab", { name: "Slash Commands" })).toHaveAttribute("aria-selected", "true");
    const promptLibraryTab = within(dialog).getByRole("tab", { name: "Prompt Library" });
    fireEvent.click(promptLibraryTab);
    expect(onTopicChange).toHaveBeenCalledWith("prompt-library");
    expect(within(dialog).getByRole("tab", { name: "Prompt Library" })).toHaveAttribute("aria-selected", "true");
  });

  it("focuses close on open and closes on Escape", () => {
    const onClose = vi.fn();
    const { rerender } = render(<StudioHelpDialog open={false} onClose={onClose} />);
    rerender(<StudioHelpDialog open onClose={onClose} />);
    expect(document.activeElement).toBe(within(screen.getByRole("dialog", { name: "Studio Help" })).getByRole("button", { name: "Close Studio Help" }));
    fireEvent.keyDown(screen.getByRole("dialog", { name: "Studio Help" }), { key: "Escape", code: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("wraps Tab from the last focusable control to the first", () => {
    render(<StudioHelpDialog open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    const first = within(dialog).getByRole("button", { name: "Close Studio Help" });
    const last = within(dialog).getByRole("button", { name: "Close" });

    last.focus();
    expect(document.activeElement).toBe(last);
    fireEvent.keyDown(last, { key: "Tab", code: "Tab" });

    expect(document.activeElement).toBe(first);
  });

  it("wraps Shift+Tab from the first focusable control to the last", () => {
    render(<StudioHelpDialog open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    const first = within(dialog).getByRole("button", { name: "Close Studio Help" });
    const last = within(dialog).getByRole("button", { name: "Close" });

    first.focus();
    expect(document.activeElement).toBe(first);
    fireEvent.keyDown(first, { key: "Tab", code: "Tab", shiftKey: true });

    expect(document.activeElement).toBe(last);
  });

  it("uses a right drawer presentation and Japanese explanatory copy with English UI nouns", () => {
    render(<StudioHelpDialog open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    expect(dialog).toHaveClass("studio-help-drawer");
    expect(dialog.parentElement).toHaveClass("studio-help-drawer-backdrop");
    expect(within(dialog).getByText(/Create → Image \/ Generate/)).toBeInTheDocument();
    expect(within(dialog).getByText(/から始めます/)).toBeInTheDocument();
  });

  it("keeps stable topic IDs and Japanese descriptions with English UI nouns", () => {
    render(<StudioHelpDialog open onClose={() => undefined} />);
    const dialog = screen.getByRole("dialog", { name: "Studio Help" });
    expect(STUDIO_HELP_TOPICS.map(({ id, label, description }) => ({ id, label, description }))).toEqual(STABLE_HELP_TOPICS);
    for (const topic of STABLE_HELP_TOPICS) {
      expect(topic.description).toMatch(/[\u3040-\u30ff\u4e00-\u9fff]/);
      expect(topic.description).not.toMatch(/\b(The shortest path|What to fill in|Prompt-first|Registry-backed)\b/);
      expect(within(dialog).getByRole("tab", { name: topic.label })).toHaveAttribute("id", `studio-help-tab-${topic.id}`);
      expect(dialog.querySelector(`#studio-help-section-${topic.id}`)).toHaveAttribute("data-help-topic", topic.id);
      expect(within(dialog).getByText(topic.description)).toBeInTheDocument();
    }
    expect(within(dialog).getAllByText(/command palette/).length).toBeGreaterThan(0);
    expect(within(dialog).getAllByText(/Character、Pose、Situation、Snippet/).length).toBeGreaterThan(0);
  });

  it("declares a readable Help body type contract in Help-only CSS", () => {
    const rules: Array<{ selector: string; sizePx: number; lineHeight?: number }> = [];
    const blockRe = /([^{}]+)\{([^}]+)\}/g;
    let match: RegExpExecArray | null;
    while ((match = blockRe.exec(helpStyles))) {
      const selector = match[1].replace(/\/\*[\s\S]*?\*\//g, " ").replace(/\s+/g, " ").trim();
      if (!selector.includes(".studio-help")) continue;
      const body = match[2];
      const lineHeightMatch = body.match(/line-height:\s*([0-9.]+)/);
      const lineHeight = lineHeightMatch ? Number(lineHeightMatch[1]) : undefined;
      for (const sizeMatch of body.matchAll(/font-size:\s*(\d+)px/g)) {
        rules.push({ selector, sizePx: Number(sizeMatch[1]), lineHeight });
      }
      for (const sizeMatch of body.matchAll(/font:\s*(?:\d+\s+)?(\d+)px/g)) {
        rules.push({ selector, sizePx: Number(sizeMatch[1]), lineHeight });
      }
    }

    expect(rules.some((rule) => rule.selector.includes(".studio-help-section-description") && rule.sizePx === 14)).toBe(true);
    expect(rules.some((rule) => rule.selector.includes(".studio-help-list") && rule.sizePx === 14)).toBe(true);
    expect(rules.some((rule) => rule.selector.includes('[role="tab"]') && rule.sizePx === 13)).toBe(true);
    expect(rules.some((rule) => /\bkbd\b/.test(rule.selector) && rule.sizePx === 12)).toBe(true);
    expect(rules.some((rule) => rule.selector.includes(".studio-help-section h3") && rule.sizePx === 15)).toBe(true);

    for (const rule of rules) {
      const isTab = rule.selector.includes('[role="tab"]');
      const isKeycap = /\bkbd\b/.test(rule.selector);
      if (isTab) {
        expect(rule.sizePx).toBe(13);
        continue;
      }
      if (isKeycap) {
        expect(rule.sizePx).toBe(12);
        continue;
      }
      expect(rule.sizePx).toBeGreaterThanOrEqual(14);
      expect(rule.sizePx).toBeLessThanOrEqual(15);
      expect([9, 10, 11]).not.toContain(rule.sizePx);
      if (rule.lineHeight !== undefined) {
        expect(rule.lineHeight).toBeGreaterThanOrEqual(1.5);
        expect(rule.lineHeight).toBeLessThanOrEqual(1.6);
      }
    }

    const bodyCopy = rules.filter((rule) => !rule.selector.includes('[role="tab"]') && !/\bkbd\b/.test(rule.selector));
    expect(bodyCopy.every((rule) => rule.sizePx === 14 || rule.sizePx === 15)).toBe(true);
  });
});

describe("StudioHelpDialog topic normalization", () => {
  it.each([
    ["quick", "quick-start"],
    ["create", "create-generate"],
    ["/help", "slash-commands"],
    ["slash-commands", "slash-commands"],
    ["shortcuts", "keyboard-shortcuts"],
    ["unknown", "quick-start"],
  ])("normalizes %s", (input, expected) => {
    expect(normalizeStudioHelpTopic(input)).toBe(expected);
  });
});
