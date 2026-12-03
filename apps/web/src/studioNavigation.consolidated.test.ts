import { describe, expect, it } from "vitest";
import {
  ADVANCED_NAVIGATION_REGISTRY,
  ALL_NAVIGATION_REGISTRY,
  CREATE_SUBTAB_REGISTRY,
  CREATE_SURFACE_REGISTRY,
  LOCAL_NAVIGATION_REGISTRY,
  UTILITY_NAVIGATION_REGISTRY,
  VIDEO_SURFACE_REGISTRY,
  WORKSPACE_NAVIGATION_REGISTRY,
  findDuplicateShortcuts,
} from "./studioNavigation";
import { getShortcutHelpSections, GLOBAL_ACTION_SHORTCUT_REGISTRY, PRODUCTION_SHORTCUT_REGISTRY, resolveStudioShortcut } from "./studioKeyboardShortcuts";

function event(init: KeyboardEventInit) {
  return new KeyboardEvent("keydown", { bubbles: true, cancelable: true, ...init });
}

describe("canonical Studio navigation contract", () => {
  it("exposes Create, Canvas, and Library as primary workspaces", () => {
    expect(WORKSPACE_NAVIGATION_REGISTRY.map((item) => item.label)).toEqual(["Create", "Canvas", "Library"]);
    expect(findDuplicateShortcuts(ALL_NAVIGATION_REGISTRY)).toEqual([]);
    expect(CREATE_SUBTAB_REGISTRY).toBe(CREATE_SURFACE_REGISTRY);
    expect(CREATE_SUBTAB_REGISTRY.map((item) => item.label)).toEqual(["Image / Generate", "Storyboard", "Video / Generate", "Video / Director"]);
  });

  it("keeps only canonical contextual and Advanced entries", () => {
    expect(ADVANCED_NAVIGATION_REGISTRY.map((item) => item.id)).toEqual(["production-graph", "pipeline", "identity", "retrieval", "diagnostics"]);
    expect(LOCAL_NAVIGATION_REGISTRY).toEqual([...CREATE_SURFACE_REGISTRY, ...VIDEO_SURFACE_REGISTRY]);
    expect(UTILITY_NAVIGATION_REGISTRY.map((item) => item.id)).toEqual(["settings", "queue", "history"]);
    const labels = getShortcutHelpSections({ view: "create" }).flatMap((section) => section.shortcuts.map((shortcut) => shortcut.label));
    expect(labels).toEqual(expect.arrayContaining(["Create", "Canvas", "Library", "Production Graph", "Diagnostics", "Storyboard"]));
    expect(labels).not.toEqual(expect.arrayContaining(["Gallery", "Activity", "Batch", "Repair", "Core Image"]));
  });

  it("shares one canonical action registry with resolver/help/production", () => {
    expect(GLOBAL_ACTION_SHORTCUT_REGISTRY.map((item) => item.id)).toEqual([
      "focus-prompt", "generate-ctrl-enter", "generate-meta-enter", "shortcut-help", "queue", "history", "assistant", "inspector", "escape",
    ]);
    expect(PRODUCTION_SHORTCUT_REGISTRY).toEqual(expect.arrayContaining([...GLOBAL_ACTION_SHORTCUT_REGISTRY]));
    expect(findDuplicateShortcuts(PRODUCTION_SHORTCUT_REGISTRY)).toEqual([]);
  });

  it("resolves canonical workspace, Advanced, and History shortcuts", () => {
    expect(resolveStudioShortcut(event({ code: "Digit2", key: "2", altKey: true }), { view: "create" })).toMatchObject({ target: { view: "canvas" } });
    expect(resolveStudioShortcut(event({ code: "Digit3", key: "3", altKey: true }), { view: "canvas" })).toMatchObject({ target: { view: "core", coreMode: "library" } });
    expect(resolveStudioShortcut(event({ code: "Digit5", key: "%", altKey: true, shiftKey: true }), { view: "advanced" })).toMatchObject({ target: { view: "advanced", advancedSubtab: "diagnostics" } });
    expect(resolveStudioShortcut(event({ code: "KeyY", key: "y", altKey: true }), { view: "core" })).toMatchObject({ type: "toggle-history" });
  });
});
