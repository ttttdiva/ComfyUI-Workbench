/**
 * Shared navigation vocabulary for Generation Studio.
 *
 * Keep this module free of React and DOM dependencies.  The app owns the
 * state and rendering; this file is the single source of truth for the
 * addresses that keyboard navigation can reach.
 */

export type View =
  | "create"
  | "canvas"
  | "core"
  | "case"
  | "settings"
  | "advanced";

export type CoreMode = "library";
export type CreateSubtab = "compose" | "video";
export type VideoSubtab = "general" | "h3" | "previs";

/** First-class destinations in the consolidated Studio shell. */
export type AdvancedSubtab = "production-graph" | "pipeline" | "identity" | "retrieval" | "diagnostics";
export type LibrarySection = "generated" | "assets" | "browser" | "materials" | "presets" | "templates" | "memory";
export type CreateSurface = "image-generate" | "image-sequence" | "video-generate" | "video-director";

/** Utility surfaces are global panels, not top-level workspaces. */
export type StudioUtilitySurface = "settings" | "queue" | "history";

export interface StudioNavigationTarget {
  view: View;
  /** Core's local mode is meaningful only when view is `core`. */
  coreMode?: CoreMode;
  /** Create's local tab is meaningful only when view is `create`. */
  createSubtab?: CreateSubtab;
  /** New shell's explicit Create mode (Image Generate/Storyboard, Video...). */
  createSurface?: CreateSurface;
  /** Video's local tab is meaningful only when createSubtab is `video`. */
  videoSubtab?: VideoSubtab;
  /** Advanced is a single route with contextual sub-surfaces. */
  advancedSubtab?: AdvancedSubtab;
  /** Library is a single route with Generated/Assets/Presets/Templates. */
  librarySection?: LibrarySection;
  /** Global utility panels intentionally do not become primary navigation. */
  utility?: StudioUtilitySurface;
}

export type ShortcutScope = "global" | "create" | "core" | "video" | "tabs";

export interface ShortcutModifiers {
  alt: boolean;
  ctrl: boolean;
  meta: boolean;
  shift: boolean;
}

/** A serialisable keyboard shortcut description used by both handlers and UI. */
export interface StudioShortcutDefinition {
  id: string;
  /** Human-readable chord (also suitable for aria-keyshortcuts). */
  shortcut: string;
  /** KeyboardEvent.code is preferred over KeyboardEvent.key for stable digits. */
  code?: string;
  /** A non-code key, currently used for the `?` discovery shortcut. */
  key?: string;
  modifiers: ShortcutModifiers;
  label: string;
  description?: string;
  scope: ShortcutScope;
  /** The action is intentionally data only; App decides how to perform it. */
  action: string;
  enabled?: boolean;
  reserved?: boolean;
  target?: StudioNavigationTarget;
  /** Optional section hint for the help dialog. */
  section?: "Workspace" | "Current workspace" | "Actions" | "Panels" | "Tabs";
}

export interface WorkspaceNavigationEntry extends StudioShortcutDefinition {
  id: "create" | "canvas" | "library";
  target: StudioNavigationTarget;
  primary: true;
}

export interface UtilityNavigationEntry extends StudioShortcutDefinition {
  id: "settings" | "queue" | "history";
  target: StudioNavigationTarget;
  utility: true;
}

export interface AdvancedNavigationEntry extends StudioShortcutDefinition {
  id: "production-graph" | "pipeline" | "identity" | "retrieval" | "diagnostics";
  target: StudioNavigationTarget;
  advanced: true;
}

export interface LocalNavigationEntry extends StudioShortcutDefinition {
  target: StudioNavigationTarget;
}

const noModifiers: ShortcutModifiers = Object.freeze({ alt: false, ctrl: false, meta: false, shift: false });

function workspaceShortcut(id: WorkspaceNavigationEntry["id"], shortcut: string, code: string, label: string, target: StudioNavigationTarget): WorkspaceNavigationEntry {
  return {
    id,
    shortcut,
    code,
    modifiers: { ...noModifiers, alt: true },
    label,
    description: `Open ${label}`,
    scope: "global",
    action: "navigate",
    section: "Workspace",
    target,
    primary: true,
  };
}

/** The only primary workspaces exposed by the consolidated shell. */
export const WORKSPACE_NAVIGATION_REGISTRY: readonly WorkspaceNavigationEntry[] = Object.freeze([
  workspaceShortcut("create", "Alt+1", "Digit1", "Create", { view: "create" }),
  workspaceShortcut("canvas", "Alt+2", "Digit2", "Canvas", { view: "canvas" }),
  workspaceShortcut("library", "Alt+3", "Digit3", "Library", { view: "core", coreMode: "library", librarySection: "generated" }),
]);
export const workspaceNavigationRegistry = WORKSPACE_NAVIGATION_REGISTRY;

function utilityShortcut(id: UtilityNavigationEntry["id"], shortcut: string, code: string, label: string, target: StudioNavigationTarget): UtilityNavigationEntry {
  return {
    id,
    shortcut,
    code,
    modifiers: { ...noModifiers, alt: true },
    label,
    description: `Open ${label}`,
    scope: "global",
    action: "toggle-panel",
    section: "Panels",
    target,
    utility: true,
  };
}

/** Settings remains a utility destination; Queue and History are global. */
export const UTILITY_NAVIGATION_REGISTRY: readonly UtilityNavigationEntry[] = Object.freeze([
  utilityShortcut("settings", "Alt+0", "Digit0", "Settings", { view: "settings", utility: "settings" }),
  utilityShortcut("queue", "Alt+Q", "KeyQ", "Queue", { view: "create", utility: "queue" }),
  utilityShortcut("history", "Alt+Y", "KeyY", "History", { view: "core", coreMode: "library", librarySection: "generated", utility: "history" }),
]);
export const utilityNavigationRegistry = UTILITY_NAVIGATION_REGISTRY;

function advancedShortcut(id: AdvancedNavigationEntry["id"], digit: string, label: string, advancedSubtab: AdvancedSubtab): AdvancedNavigationEntry {
  return {
    id,
    shortcut: `Alt+Shift+${digit}`,
    code: `Digit${digit}`,
    modifiers: { ...noModifiers, alt: true, shift: true },
    label,
    description: `Open ${label}`,
    scope: "global",
    action: "navigate",
    section: "Workspace",
    target: { view: "advanced", advancedSubtab },
    advanced: true,
  };
}

/** Advanced is intentionally one grouped destination with five surfaces. */
export const ADVANCED_NAVIGATION_REGISTRY: readonly AdvancedNavigationEntry[] = Object.freeze([
  advancedShortcut("production-graph", "1", "Production Graph", "production-graph"),
  advancedShortcut("pipeline", "2", "Pipeline", "pipeline"),
  advancedShortcut("identity", "3", "Identity", "identity"),
  advancedShortcut("retrieval", "4", "Retrieval", "retrieval"),
  advancedShortcut("diagnostics", "5", "Diagnostics", "diagnostics"),
]);
export const advancedNavigationRegistry = ADVANCED_NAVIGATION_REGISTRY;

/** All production-facing top-level entries. */
export const CONSOLIDATED_NAVIGATION_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  ...WORKSPACE_NAVIGATION_REGISTRY,
  ...UTILITY_NAVIGATION_REGISTRY,
  ...ADVANCED_NAVIGATION_REGISTRY,
]);
export const consolidatedNavigationRegistry = CONSOLIDATED_NAVIGATION_REGISTRY;

/** Create's user-facing modes. */
export const CREATE_SURFACE_REGISTRY: readonly LocalNavigationEntry[] = Object.freeze([
  {
    id: "create-image-generate",
    shortcut: "Alt+Shift+1",
    code: "Digit1",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Image / Generate",
    description: "Generate a single image",
    scope: "create",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "compose", createSurface: "image-generate" },
  },
  {
    id: "create-image-sequence",
    shortcut: "Alt+Shift+2",
    code: "Digit2",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Storyboard",
    description: "Organize ordered scenes in a Storyboard",
    scope: "create",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "compose", createSurface: "image-sequence" },
  },
  {
    id: "create-video-generate",
    shortcut: "Alt+Shift+3",
    code: "Digit3",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Video / Generate",
    description: "Generate a video",
    scope: "create",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "video", videoSubtab: "general", createSurface: "video-generate" },
  },
  {
    id: "create-video-director",
    shortcut: "Alt+Shift+4",
    code: "Digit4",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Video / Director",
    description: "Direct a MiniMax H3 video",
    scope: "create",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "video", videoSubtab: "h3", createSurface: "video-director" },
  },
]);
export const createSurfaceRegistry = CREATE_SURFACE_REGISTRY;

/** Production Create registry. */
export const CREATE_SUBTAB_REGISTRY: readonly LocalNavigationEntry[] = CREATE_SURFACE_REGISTRY;
export const createSubtabRegistry = CREATE_SUBTAB_REGISTRY;

export const VIDEO_SURFACE_REGISTRY: readonly LocalNavigationEntry[] = Object.freeze([
  {
    id: "video-generate",
    shortcut: "Alt+Shift+3",
    code: "Digit3",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Generate",
    description: "Generate a video",
    scope: "video",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "video", videoSubtab: "general", createSurface: "video-generate" },
  },
  {
    id: "video-director",
    shortcut: "Alt+Shift+4",
    code: "Digit4",
    modifiers: { ...noModifiers, alt: true, shift: true },
    label: "Director",
    description: "Direct a MiniMax H3 video",
    scope: "video",
    action: "navigate",
    section: "Current workspace",
    target: { view: "create", createSubtab: "video", videoSubtab: "h3", createSurface: "video-director" },
  },
]);
export const videoSurfaceRegistry = VIDEO_SURFACE_REGISTRY;

/** Production contextual entries. */
export const LOCAL_NAVIGATION_REGISTRY: readonly LocalNavigationEntry[] = Object.freeze([
  ...CREATE_SURFACE_REGISTRY,
  ...VIDEO_SURFACE_REGISTRY,
]);
export const localNavigationRegistry = LOCAL_NAVIGATION_REGISTRY;

export const ALL_NAVIGATION_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  ...WORKSPACE_NAVIGATION_REGISTRY,
  ...UTILITY_NAVIGATION_REGISTRY,
  ...LOCAL_NAVIGATION_REGISTRY,
  ...ADVANCED_NAVIGATION_REGISTRY,
]);
export const allNavigationRegistry = ALL_NAVIGATION_REGISTRY;

/** Return production-visible workspace entries. */
export function getPrimaryNavigationEntries(): readonly WorkspaceNavigationEntry[] {
  return WORKSPACE_NAVIGATION_REGISTRY;
}

export function getAdvancedNavigationEntries(): readonly AdvancedNavigationEntry[] {
  return ADVANCED_NAVIGATION_REGISTRY;
}

/**
 * A stable signature for duplicate detection. Contextual registries may reuse a
 * chord (Core Alt+Shift+1 and Create Alt+Shift+1), so scope is part of the key.
 */
export function shortcutSignature(shortcut: Pick<StudioShortcutDefinition, "scope" | "code" | "key" | "modifiers">): string {
  const { modifiers } = shortcut;
  const modifiersPart = [
    modifiers.ctrl && "Ctrl",
    modifiers.meta && "Meta",
    modifiers.alt && "Alt",
    modifiers.shift && "Shift",
  ].filter(Boolean).join("+");
  const keyPart = shortcut.code ?? shortcut.key ?? "";
  return `${shortcut.scope}:${modifiersPart ? `${modifiersPart}+` : ""}${keyPart}`.toLowerCase();
}

export function findDuplicateShortcuts(shortcuts: readonly StudioShortcutDefinition[] = ALL_NAVIGATION_REGISTRY): StudioShortcutDefinition[][] {
  const bySignature = new Map<string, StudioShortcutDefinition[]>();
  shortcuts.forEach((shortcut) => {
    const signature = shortcutSignature(shortcut);
    const bucket = bySignature.get(signature);
    if (bucket) bucket.push(shortcut);
    else bySignature.set(signature, [shortcut]);
  });
  return Array.from(bySignature.values()).filter((bucket) => bucket.length > 1);
}

/** Throws a useful error in tests/development when one scope claims a chord twice. */
export function assertNoDuplicateShortcuts(shortcuts: readonly StudioShortcutDefinition[] = ALL_NAVIGATION_REGISTRY): void {
  const duplicates = findDuplicateShortcuts(shortcuts);
  if (duplicates.length === 0) return;
  const details = duplicates.map((bucket) => bucket.map((shortcut) => shortcut.id).join(", ")).join("; ");
  throw new Error(`Duplicate Studio shortcuts: ${details}`);
}

// Keep import-time behaviour deterministic. Consumers can call the assertion
// directly in tests; this development check does not make production bundles
// depend on process.env or a Node global.
if (import.meta.env?.DEV) {
  assertNoDuplicateShortcuts();
  assertNoDuplicateShortcuts(CONSOLIDATED_NAVIGATION_REGISTRY);
}
