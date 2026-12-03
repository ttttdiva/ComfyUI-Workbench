import { describe, expect, it } from "vitest";
import { CREATE_SUBTAB_REGISTRY, assertNoDuplicateShortcuts } from "./studioNavigation";
import {
  getShortcutHelpSections,
  handleTablistKeydown,
  isEditableStudioTarget,
  isIgnoredStudioKeyboardEvent,
  resolveStudioShortcut,
  resolveTablistNavigation,
} from "./studioKeyboardShortcuts";

function keydown(init: KeyboardEventInit = {}): KeyboardEvent {
  return new KeyboardEvent("keydown", { bubbles: true, cancelable: true, ...init });
}

describe("Generation Studio keyboard registry", () => {
  it("keeps the canonical workspace and action shortcuts", () => {
    expect(CREATE_SUBTAB_REGISTRY.map((entry) => [entry.shortcut, entry.target.createSubtab, entry.target.createSurface])).toEqual([
      ["Alt+Shift+1", "compose", "image-generate"],
      ["Alt+Shift+2", "compose", "image-sequence"],
      ["Alt+Shift+3", "video", "video-generate"],
      ["Alt+Shift+4", "video", "video-director"],
    ]);
    expect(() => assertNoDuplicateShortcuts()).not.toThrow();
  });

  it("uses KeyboardEvent.code for shifted digit chords", () => {
    const action = resolveStudioShortcut(keydown({ code: "Digit3", key: "#", altKey: true, shiftKey: true }), { view: "create" });
    expect(action).toMatchObject({ type: "navigate", shortcutId: "create-video-generate", target: { view: "create", createSubtab: "video", createSurface: "video-generate" } });
  });
});

describe("Generation Studio event guards", () => {
  it.each([
    ["repeat", keydown({ code: "Digit1", key: "1", altKey: true, repeat: true })],
    ["IME flag", keydown({ code: "Digit1", key: "1", altKey: true, isComposing: true })],
    ["IME keyCode", keydown({ code: "Digit1", key: "1", altKey: true, keyCode: 229 })],
    ["child preventDefault", (() => { const event = keydown({ code: "Digit1", key: "1", altKey: true }); event.preventDefault(); return event; })()],
  ])("ignores %s", (_label, event) => {
    expect(isIgnoredStudioKeyboardEvent(event)).toBe(true);
    expect(resolveStudioShortcut(event, { view: "create" })).toBeUndefined();
  });

  it("does not claim modified generation or browser chords", () => {
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", ctrlKey: true, shiftKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Digit1", key: "1", ctrlKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "KeyL", key: "l", ctrlKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "KeyP", key: "p", ctrlKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "KeyS", key: "s", ctrlKey: true }), { view: "create" })).toBeUndefined();
  });

  it("keeps question mark as ordinary input in editable controls", () => {
    const input = document.createElement("textarea");
    document.body.append(input);
    const event = keydown({ key: "?", code: "Slash" });
    Object.defineProperty(event, "target", { value: input });
    expect(isEditableStudioTarget(input)).toBe(true);
    expect(resolveStudioShortcut(event, { view: "create" })).toBeUndefined();
    input.remove();
  });

  it("allows canonical navigation and prompt focus while an input is focused", () => {
    const input = document.createElement("input");
    document.body.append(input);
    const alt = keydown({ code: "Digit1", key: "1", altKey: true });
    Object.defineProperty(alt, "target", { value: input });
    expect(resolveStudioShortcut(alt, { view: "create" })).toMatchObject({ type: "navigate", target: { view: "create" } });
    const focus = keydown({ code: "KeyJ", key: "j", ctrlKey: true });
    Object.defineProperty(focus, "target", { value: input });
    expect(resolveStudioShortcut(focus, { view: "core" })).toMatchObject({ type: "focus-prompt", target: "compose" });
    input.remove();
  });
});

describe("Generation Studio canonical resolution", () => {
  it("resolves canonical workspace, Create surfaces, panels, and history", () => {
    expect(resolveStudioShortcut(keydown({ code: "Digit1", key: "1", altKey: true }), { view: "create" })).toMatchObject({ type: "navigate", target: { view: "create" } });
    expect(resolveStudioShortcut(keydown({ code: "Digit2", key: "2", altKey: true }), { view: "create" })).toMatchObject({ type: "navigate", target: { view: "canvas" } });
    expect(resolveStudioShortcut(keydown({ code: "Digit3", key: "3", altKey: true }), { view: "create" })).toMatchObject({ type: "navigate", target: { view: "core", coreMode: "library" } });
    expect(resolveStudioShortcut(keydown({ code: "Digit0", key: "0", altKey: true }), { view: "create" })).toMatchObject({ type: "navigate", target: { view: "settings" } });
    expect(resolveStudioShortcut(keydown({ code: "KeyQ", key: "q", altKey: true }), { view: "create" })).toMatchObject({ type: "toggle-panel", panel: "queue" });
    expect(resolveStudioShortcut(keydown({ code: "KeyY", key: "y", altKey: true }), { view: "core" })).toMatchObject({ type: "toggle-history", panel: "history" });
    expect(resolveStudioShortcut(keydown({ code: "Digit4", key: "$", altKey: true, shiftKey: true }), { view: "create" })).toMatchObject({ type: "navigate", target: { createSurface: "video-director" } });
  });

  it("rejects removed navigation and generation shortcuts", () => {
    for (const code of ["Digit4", "Digit5", "Digit6"]) {
      expect(resolveStudioShortcut(keydown({ code, altKey: true }), { view: "create" })).toBeUndefined();
    }
    expect(resolveStudioShortcut(keydown({ code: "KeyV", key: "V", altKey: true, shiftKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "KeyH", key: "H", altKey: true, shiftKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Digit2", key: "@", altKey: true, shiftKey: true }), { view: "core" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", ctrlKey: true }), { view: "core" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", metaKey: true }), { view: "core" })).toBeUndefined();
  });

  it("keeps generation explicit to the current Create surface", () => {
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", ctrlKey: true }), { view: "create", createSubtab: "video", videoSubtab: "general" })).toMatchObject({ type: "generate", surface: "video" });
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", metaKey: true }), { view: "create", createSubtab: "video", videoSubtab: "h3" })).toMatchObject({ type: "generate", surface: "h3" });
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", ctrlKey: true }), { view: "core", coreMode: "library" })).toBeUndefined();
  });

  it("focuses the canonical image prompt when leaving Library", () => {
    expect(resolveStudioShortcut(keydown({ code: "KeyJ", key: "j", ctrlKey: true }), { view: "core", coreMode: "library" })).toMatchObject({
      type: "focus-prompt",
      focusAfterNavigation: true,
      navigationTarget: { view: "create", createSubtab: "compose", createSurface: "image-generate" },
    });
  });

  it("resolves Advanced shortcuts only on the Advanced surface", () => {
    expect(resolveStudioShortcut(keydown({ code: "Digit5", key: "%", altKey: true, shiftKey: true }), { view: "advanced" })).toMatchObject({ target: { view: "advanced", advancedSubtab: "diagnostics" } });
    expect(resolveStudioShortcut(keydown({ code: "Digit5", key: "%", altKey: true, shiftKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Digit4", key: "$", altKey: true, shiftKey: true }), { view: "create" })).toMatchObject({ target: { view: "create", createSurface: "video-director" } });
  });

  it("blocks navigation and generation behind aria-modal but leaves Escape available", () => {
    const modal = document.createElement("div");
    modal.setAttribute("aria-modal", "true");
    document.body.append(modal);
    expect(resolveStudioShortcut(keydown({ code: "Digit1", key: "1", altKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Enter", key: "Enter", ctrlKey: true }), { view: "create" })).toBeUndefined();
    expect(resolveStudioShortcut(keydown({ code: "Escape", key: "Escape" }), { view: "create" })).toMatchObject({ type: "close-overlay" });
    modal.remove();
  });
});

describe("tablist navigation", () => {
  function setup() {
    const tablist = document.createElement("div");
    tablist.setAttribute("role", "tablist");
    const first = document.createElement("button");
    first.setAttribute("role", "tab");
    const disabled = document.createElement("button");
    disabled.setAttribute("role", "tab");
    disabled.setAttribute("aria-disabled", "true");
    const last = document.createElement("button");
    last.setAttribute("role", "tab");
    tablist.append(first, disabled, last);
    document.body.append(tablist);
    return { tablist, first, disabled, last };
  }

  it("skips disabled tabs and supports Home/End", () => {
    const { tablist, first, disabled, last } = setup();
    const right = keydown({ code: "ArrowRight", key: "ArrowRight" });
    Object.defineProperty(right, "target", { value: first });
    expect(resolveTablistNavigation(right)).toMatchObject({ tab: last, direction: "next" });
    const home = keydown({ code: "Home", key: "Home" });
    Object.defineProperty(home, "target", { value: last });
    expect(resolveTablistNavigation(home)?.tab).toBe(first);
    const end = keydown({ code: "End", key: "End" });
    Object.defineProperty(end, "target", { value: first });
    expect(handleTablistKeydown(end)).toBe(last);
    expect(document.activeElement).toBe(last);
    disabled.remove();
    tablist.remove();
  });

  it("isolates nested tablists", () => {
    const outer = document.createElement("div");
    outer.setAttribute("role", "tablist");
    const outerTab = document.createElement("button");
    outerTab.setAttribute("role", "tab");
    const inner = document.createElement("div");
    inner.setAttribute("role", "tablist");
    const innerTab = document.createElement("button");
    innerTab.setAttribute("role", "tab");
    inner.append(innerTab);
    outer.append(outerTab, inner);
    document.body.append(outer);
    const event = keydown({ code: "ArrowRight", key: "ArrowRight" });
    Object.defineProperty(event, "target", { value: innerTab });
    expect(resolveTablistNavigation(event)?.tab).toBe(innerTab);
    outer.remove();
  });
});

describe("shortcut help metadata", () => {
  it("lists only canonical Create shortcuts", () => {
    const current = getShortcutHelpSections({ view: "create" }).find((section) => section.title === "Current workspace");
    expect(current?.shortcuts.map((shortcut) => shortcut.shortcut)).toEqual(["Alt+Shift+1", "Alt+Shift+2", "Alt+Shift+3", "Alt+Shift+4"]);
    expect(current?.shortcuts.some((shortcut) => shortcut.reserved)).toBe(false);
  });
});
