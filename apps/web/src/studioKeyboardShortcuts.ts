/** Pure keyboard contract for Generation Studio.
 *
 * The App owns one window-level listener and can use `resolveStudioShortcut`
 * to translate an event into an intent.  This module deliberately does not
 * call APIs, mutate React state, or click arbitrary buttons.
 */

import {
  ALL_NAVIGATION_REGISTRY,
  CREATE_SURFACE_REGISTRY,
  ADVANCED_NAVIGATION_REGISTRY,
  WORKSPACE_NAVIGATION_REGISTRY,
  UTILITY_NAVIGATION_REGISTRY,
  VIDEO_SURFACE_REGISTRY,
  assertNoDuplicateShortcuts,
  shortcutSignature,
} from "./studioNavigation";
import type {
  CoreMode,
  CreateSubtab,
  ShortcutModifiers,
  StudioNavigationTarget,
  StudioShortcutDefinition,
  View,
  VideoSubtab,
} from "./studioNavigation";

export type StudioPanel = "queue" | "assistant" | "inspector";
export type StudioGlobalPanel = StudioPanel | "history";
export type PromptFocusTarget = "compose" | "video" | "h3";
export type GenerationSurface = "image" | "video" | "h3";

export interface StudioShortcutContext {
  view?: View;
  coreMode?: CoreMode;
  createSubtab?: CreateSubtab;
  videoSubtab?: VideoSubtab;
  /** Explicit state is preferred by the App; DOM is a safe fallback. */
  ariaModalOpen?: boolean;
  modalOpen?: boolean;
  /** Pass null when the caller has explicitly handled the owning overlay. */
  modalRoot?: ParentNode | null;
}

/** Alias used by integrations that call the state a navigation context. */
export type StudioNavigationContext = StudioShortcutContext;

interface ActionBase {
  /** Registry id that produced this intent. */
  shortcutId: string;
}

export interface NavigateShortcutAction extends ActionBase {
  type: "navigate";
  kind: "navigate";
  target: StudioNavigationTarget;
}

export interface FocusPromptShortcutAction extends ActionBase {
  type: "focus-prompt";
  kind: "focus-prompt";
  target: PromptFocusTarget;
  /** True when the caller must mount Create/Compose before focusing. */
  focusAfterNavigation: boolean;
  navigationTarget?: StudioNavigationTarget;
}

export interface GenerateShortcutAction extends ActionBase {
  type: "generate";
  kind: "generate";
  surface: GenerationSurface;
}

export interface TogglePanelShortcutAction extends ActionBase {
  type: "toggle-panel";
  kind: "toggle-panel";
  panel: StudioPanel;
}

export interface ToggleHistoryShortcutAction extends ActionBase {
  type: "toggle-history";
  kind: "toggle-history";
  panel: "history";
}

export interface OpenHelpShortcutAction extends ActionBase {
  type: "open-help";
  kind: "open-help";
}

export interface CloseOverlayShortcutAction extends ActionBase {
  type: "close-overlay";
  kind: "close-overlay";
}

export type StudioShortcutAction =
  | NavigateShortcutAction
  | FocusPromptShortcutAction
  | GenerateShortcutAction
  | TogglePanelShortcutAction
  | ToggleHistoryShortcutAction
  | OpenHelpShortcutAction
  | CloseOverlayShortcutAction;

const noModifiers: ShortcutModifiers = Object.freeze({ alt: false, ctrl: false, meta: false, shift: false });

function actionShortcut(
  id: string,
  shortcut: string,
  code: string | undefined,
  modifiers: Partial<ShortcutModifiers>,
  label: string,
  description: string,
  action: string,
  section: StudioShortcutDefinition["section"],
  key?: string,
): StudioShortcutDefinition {
  return {
    id,
    shortcut,
    code,
    key,
    modifiers: { ...noModifiers, ...modifiers },
    label,
    description,
    scope: "global",
    action,
    section,
  };
}

/** Canonical actions shared by the resolver and shortcut help. */
export const GLOBAL_ACTION_SHORTCUT_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  actionShortcut("focus-prompt", "Ctrl+J", "KeyJ", { ctrl: true }, "Focus prompt", "Focus the current generation prompt", "focus-prompt", "Actions"),
  actionShortcut("generate-ctrl-enter", "Ctrl+Enter", "Enter", { ctrl: true }, "Generate", "Run the current generation action", "generate", "Actions"),
  actionShortcut("generate-meta-enter", "Meta+Enter", "Enter", { meta: true }, "Generate", "Run the current generation action", "generate", "Actions"),
  actionShortcut("shortcut-help", "?", undefined, {}, "Shortcut help", "Show keyboard shortcuts", "open-help", "Actions", "?"),
  actionShortcut("queue", "Alt+Q", "KeyQ", { alt: true }, "Queue", "Toggle the queue panel", "toggle-queue", "Panels"),
  actionShortcut("history", "Alt+Y", "KeyY", { alt: true }, "History", "Toggle generated history", "toggle-history", "Panels"),
  actionShortcut("assistant", "Alt+A", "KeyA", { alt: true }, "Assistant", "Toggle the assistant sheet", "toggle-assistant", "Panels"),
  actionShortcut("inspector", "Alt+I", "KeyI", { alt: true }, "Inspector", "Toggle the inspector sheet", "toggle-inspector", "Panels"),
  actionShortcut("escape", "Escape", "Escape", {}, "Close overlay", "Close the topmost Studio-owned overlay", "close-overlay", "Panels"),
]);

export const PRODUCTION_SHORTCUT_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  ...WORKSPACE_NAVIGATION_REGISTRY,
  ...ADVANCED_NAVIGATION_REGISTRY,
  ...CREATE_SURFACE_REGISTRY,
  ...GLOBAL_ACTION_SHORTCUT_REGISTRY,
]);
export const productionShortcutRegistry = PRODUCTION_SHORTCUT_REGISTRY;

export const GLOBAL_SHORTCUT_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  ...WORKSPACE_NAVIGATION_REGISTRY,
  ...GLOBAL_ACTION_SHORTCUT_REGISTRY,
]);
export const globalShortcutRegistry = GLOBAL_SHORTCUT_REGISTRY;

const TABLIST_SHORTCUT_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  { id: "tab-arrow-left", shortcut: "ArrowLeft", code: "ArrowLeft", modifiers: noModifiers, label: "Previous tab", description: "Focus and activate the previous enabled tab", scope: "tabs", action: "tablist", section: "Tabs" },
  { id: "tab-arrow-right", shortcut: "ArrowRight", code: "ArrowRight", modifiers: noModifiers, label: "Next tab", description: "Focus and activate the next enabled tab", scope: "tabs", action: "tablist", section: "Tabs" },
  { id: "tab-home", shortcut: "Home", code: "Home", modifiers: noModifiers, label: "First tab", description: "Focus and activate the first enabled tab", scope: "tabs", action: "tablist", section: "Tabs" },
  { id: "tab-end", shortcut: "End", code: "End", modifiers: noModifiers, label: "Last tab", description: "Focus and activate the last enabled tab", scope: "tabs", action: "tablist", section: "Tabs" },
]);

export const TAB_SHORTCUT_REGISTRY = TABLIST_SHORTCUT_REGISTRY;
export const tabShortcutRegistry = TABLIST_SHORTCUT_REGISTRY;

export const ALL_STUDIO_SHORTCUT_REGISTRY: readonly StudioShortcutDefinition[] = Object.freeze([
  ...PRODUCTION_SHORTCUT_REGISTRY,
  ...TABLIST_SHORTCUT_REGISTRY,
]);
export const studioShortcutRegistry = ALL_STUDIO_SHORTCUT_REGISTRY;

/** Return only production shortcuts visible for a current workspace. */
export function getCurrentWorkspaceShortcuts(context: Pick<StudioShortcutContext, "view" | "createSubtab">): readonly StudioShortcutDefinition[] {
  if (context.view === "advanced") return ADVANCED_NAVIGATION_REGISTRY;
  if (context.view === "create") return [...CREATE_SURFACE_REGISTRY];
  return [];
}

export interface ShortcutHelpSection {
  title: "Workspace" | "Current workspace" | "Actions" | "Panels" | "Tabs";
  shortcuts: readonly StudioShortcutDefinition[];
}

/** Build help content from the same definitions consumed by the resolver. */
export function getShortcutHelpSections(context: Pick<StudioShortcutContext, "view" | "createSubtab"> = {}): ShortcutHelpSection[] {
  const current = getCurrentWorkspaceShortcuts(context);
  const bySection = new Map<ShortcutHelpSection["title"], StudioShortcutDefinition[]>([
    ["Workspace", [...WORKSPACE_NAVIGATION_REGISTRY, ...ADVANCED_NAVIGATION_REGISTRY]],
    ["Current workspace", [...current]],
    ["Actions", GLOBAL_ACTION_SHORTCUT_REGISTRY.filter((shortcut) => shortcut.section === "Actions")],
    ["Panels", [
      ...GLOBAL_ACTION_SHORTCUT_REGISTRY.filter((shortcut) => shortcut.section === "Panels"),
      ...UTILITY_NAVIGATION_REGISTRY.filter((shortcut) => shortcut.id === "settings"),
    ]],
    ["Tabs", [...TABLIST_SHORTCUT_REGISTRY]],
  ]);
  return Array.from(bySection, ([title, shortcuts]) => ({ title, shortcuts }));
}
export const shortcutHelpSections = getShortcutHelpSections;
export const getProductionShortcutHelpSections = getShortcutHelpSections;

export function formatShortcut(shortcut: Pick<StudioShortcutDefinition, "shortcut">): string {
  return shortcut.shortcut;
}

/** Development/test assertion for the complete static registry. */
export function assertStudioShortcutRegistry(): void {
  assertNoDuplicateShortcuts(ALL_STUDIO_SHORTCUT_REGISTRY);
}

if (import.meta.env?.DEV) assertStudioShortcutRegistry();

function isModifierStateExact(event: KeyboardEvent, modifiers: ShortcutModifiers): boolean {
  return Boolean(event.altKey) === modifiers.alt
    && Boolean(event.ctrlKey) === modifiers.ctrl
    && Boolean(event.metaKey) === modifiers.meta
    && Boolean(event.shiftKey) === modifiers.shift;
}

/** Exact modifier matching is intentionally strict for every claimed chord. */
export function matchesStudioShortcut(event: KeyboardEvent, shortcut: Pick<StudioShortcutDefinition, "code" | "key" | "modifiers">): boolean {
  // The question mark is reported as key="?" with Shift on a US keyboard,
  // while tests and some international layouts report no Shift.  It still
  // must not claim Ctrl/Alt/Meta text editing shortcuts.
  if (shortcut.key === "?") {
    return event.key === "?" && !event.ctrlKey && !event.altKey && !event.metaKey;
  }
  if (!isModifierStateExact(event, shortcut.modifiers)) return false;
  if (shortcut.code) return event.code === shortcut.code;
  return shortcut.key ? event.key === shortcut.key : false;
}

export function isComposingKeyboardEvent(event: Pick<KeyboardEvent, "isComposing" | "keyCode">): boolean {
  return Boolean(event.isComposing) || event.keyCode === 229;
}

/** Common guard for the single global listener. */
export function isIgnoredStudioKeyboardEvent(event: Pick<KeyboardEvent, "defaultPrevented" | "repeat" | "isComposing" | "keyCode">): boolean {
  return Boolean(event.defaultPrevented) || Boolean(event.repeat) || isComposingKeyboardEvent(event);
}
export const shouldIgnoreStudioKeyboardEvent = isIgnoredStudioKeyboardEvent;

function isElement(value: EventTarget | null): value is Element {
  return typeof Element !== "undefined" && value instanceof Element;
}

/** True for controls where `?` is ordinary input, including nested editables. */
export function isEditableStudioTarget(target: EventTarget | null): boolean {
  if (!isElement(target)) return false;
  const element = target as HTMLElement;
  const tagName = element.tagName.toLowerCase();
  if (tagName === "input" || tagName === "textarea" || tagName === "select") return true;
  if (element.isContentEditable || element.getAttribute("contenteditable") === "true" || element.getAttribute("contenteditable") === "") return true;
  return Boolean(element.closest("[contenteditable='true'], [contenteditable='']"));
}
export const isEditableTarget = isEditableStudioTarget;

function hasVisibleAriaModal(root: ParentNode): boolean {
  const dialogs = root.querySelectorAll?.('[aria-modal="true"]');
  if (!dialogs) return false;
  return Array.from(dialogs).some((dialog) => {
    const element = dialog as HTMLElement;
    return !element.hidden && element.getAttribute("aria-hidden") !== "true";
  });
}

/** Predicate kept public so App/tests can share the exact modal guard. */
export function hasOpenAriaModal(root?: ParentNode | null): boolean {
  if (root !== undefined) return root ? hasVisibleAriaModal(root) : false;
  if (typeof document === "undefined") return false;
  return hasVisibleAriaModal(document);
}
export const isAriaModalOpen = hasOpenAriaModal;

export function isStudioModalOpen(context: StudioShortcutContext = {}): boolean {
  return Boolean(context.ariaModalOpen || context.modalOpen)
    || hasOpenAriaModal(context.modalRoot);
}
export const shouldBlockStudioNavigation = isStudioModalOpen;

function currentGenerationSurface(context: StudioShortcutContext): GenerationSurface | undefined {
  if (context.view !== "create") return undefined;
  const createSubtab = context.createSubtab ?? "compose";
  if (createSubtab === "compose") return "image";
  return createSubtab === "video" ? ((context.videoSubtab ?? "general") === "h3" ? "h3" : "video") : undefined;
}

export function resolvePromptFocusTarget(context: StudioShortcutContext = {}): FocusPromptShortcutAction {
  if (context.view === "create" && context.createSubtab === "video") {
    const target: PromptFocusTarget = context.videoSubtab === "h3" ? "h3" : "video";
    return { type: "focus-prompt", kind: "focus-prompt", target, focusAfterNavigation: false, shortcutId: "focus-prompt" };
  }
  if (context.view === "create" && (context.createSubtab ?? "compose") === "compose") {
    return { type: "focus-prompt", kind: "focus-prompt", target: "compose", focusAfterNavigation: false, shortcutId: "focus-prompt" };
  }
  const navigationTarget: StudioNavigationTarget = {
    view: "create",
    createSubtab: "compose",
    createSurface: "image-generate",
  };
  return {
    type: "focus-prompt",
    kind: "focus-prompt",
    target: "compose",
    focusAfterNavigation: true,
    navigationTarget,
    shortcutId: "focus-prompt",
  };
}

function escapeAction(): CloseOverlayShortcutAction {
  return { type: "close-overlay", kind: "close-overlay", shortcutId: "escape" };
}

/**
 * Resolve one event into one Studio intent.  Undefined means the browser (or
 * a child component) retains ownership of the event.
 */
export function resolveStudioShortcut(event: KeyboardEvent, context: StudioShortcutContext = {}): StudioShortcutAction | undefined {
  if (isIgnoredStudioKeyboardEvent(event)) return undefined;

  // Escape is the only Studio command allowed while a modal owns the surface.
  const isEscape = event.code === "Escape" || event.key === "Escape";
  if (isEscape) return escapeAction();
  if (isStudioModalOpen(context)) return undefined;

  const helpShortcut = GLOBAL_ACTION_SHORTCUT_REGISTRY.find((shortcut) => shortcut.id === "shortcut-help");
  if (helpShortcut && matchesStudioShortcut(event, helpShortcut) && !isEditableStudioTarget(event.target)) {
    return { type: "open-help", kind: "open-help", shortcutId: helpShortcut.id };
  }

  const primary = WORKSPACE_NAVIGATION_REGISTRY.find((shortcut) => matchesStudioShortcut(event, shortcut));
  if (primary) {
    return { type: "navigate", kind: "navigate", target: primary.target, shortcutId: primary.id };
  }

  const settingsShortcut = UTILITY_NAVIGATION_REGISTRY.find((shortcut) => shortcut.id === "settings" && matchesStudioShortcut(event, shortcut));
  if (settingsShortcut) return { type: "navigate", kind: "navigate", target: settingsShortcut.target, shortcutId: settingsShortcut.id };

  // Create owns Alt+Shift digit chords for its media modes. Advanced uses
  // the same chord family only when the grouped Advanced surface is active;
  // this avoids stealing Image/Video shortcuts from the primary workflow.
  if (context.view === "advanced") {
    const advanced = ADVANCED_NAVIGATION_REGISTRY.find((shortcut) => matchesStudioShortcut(event, shortcut));
    if (advanced) return { type: "navigate", kind: "navigate", target: advanced.target, shortcutId: advanced.id };
  }

  const panelShortcuts: Array<[string, StudioPanel]> = [["queue", "queue"], ["assistant", "assistant"], ["inspector", "inspector"]];
  for (const [id, panel] of panelShortcuts) {
    const shortcut = GLOBAL_ACTION_SHORTCUT_REGISTRY.find((candidate) => candidate.id === id);
    if (shortcut && matchesStudioShortcut(event, shortcut)) return { type: "toggle-panel", kind: "toggle-panel", panel, shortcutId: id };
  }

  const historyShortcut = GLOBAL_ACTION_SHORTCUT_REGISTRY.find((shortcut) => shortcut.id === "history");
  if (historyShortcut && matchesStudioShortcut(event, historyShortcut)) {
    return { type: "toggle-history", kind: "toggle-history", panel: "history", shortcutId: historyShortcut.id };
  }

  const focusShortcut = GLOBAL_ACTION_SHORTCUT_REGISTRY.find((shortcut) => shortcut.id === "focus-prompt");
  if (focusShortcut && matchesStudioShortcut(event, focusShortcut)) return resolvePromptFocusTarget(context);

  const generateShortcuts = GLOBAL_ACTION_SHORTCUT_REGISTRY.filter((shortcut) => shortcut.action === "generate");
  const generateShortcut = generateShortcuts.find((shortcut) => matchesStudioShortcut(event, shortcut));
  if (generateShortcut) {
    const surface = currentGenerationSurface(context);
    return surface ? { type: "generate", kind: "generate", surface, shortcutId: generateShortcut.id } : undefined;
  }

  if (context.view === "create") {
    const localRegistry = [...CREATE_SURFACE_REGISTRY, ...VIDEO_SURFACE_REGISTRY];
    const local = localRegistry.find((shortcut) => matchesStudioShortcut(event, shortcut));
    if (local && local.enabled !== false && local.reserved !== true) return { type: "navigate", kind: "navigate", target: local.target, shortcutId: local.id };
  }
  return undefined;
}

export const resolveShortcut = resolveStudioShortcut;
export const resolveStudioKeyboardShortcut = resolveStudioShortcut;

export interface TablistNavigationResult {
  tab: HTMLElement;
  tablist: Element;
  direction: "previous" | "next" | "first" | "last";
}

function isEnabledTab(tab: HTMLElement): boolean {
  const disabled = tab.hasAttribute("disabled") || ("disabled" in tab && Boolean((tab as HTMLElement & { disabled?: boolean }).disabled));
  return !disabled && tab.getAttribute("aria-disabled") !== "true" && !tab.hidden;
}

/** Return enabled direct/nested tabs belonging to exactly this tablist. */
export function getEnabledTablistTabs(tablist: Element): HTMLElement[] {
  return Array.from(tablist.querySelectorAll<HTMLElement>('[role="tab"]'))
    .filter((tab) => tab.closest('[role="tablist"]') === tablist && isEnabledTab(tab));
}
export const enabledTabsInTablist = getEnabledTablistTabs;

function tablistEventCode(event: KeyboardEvent): "ArrowLeft" | "ArrowRight" | "Home" | "End" | undefined {
  if (event.code === "ArrowLeft" || event.key === "ArrowLeft") return "ArrowLeft";
  if (event.code === "ArrowRight" || event.key === "ArrowRight") return "ArrowRight";
  if (event.code === "Home" || event.key === "Home") return "Home";
  if (event.code === "End" || event.key === "End") return "End";
  return undefined;
}

/** Resolve tablist movement without touching nested tablists. */
export function resolveTablistNavigation(event: KeyboardEvent, target: EventTarget | null = event.target): TablistNavigationResult | undefined {
  if (isIgnoredStudioKeyboardEvent(event)) return undefined;
  if (!isElement(target) || target.getAttribute("role") !== "tab") return undefined;
  if (!isModifierStateExact(event, noModifiers)) return undefined;
  const key = tablistEventCode(event);
  if (!key) return undefined;
  const tablist = target.closest('[role="tablist"]');
  if (!tablist) return undefined;
  const tabs = getEnabledTablistTabs(tablist);
  if (tabs.length === 0) return undefined;
  const currentIndex = tabs.indexOf(target as HTMLElement);
  let nextIndex: number;
  let direction: TablistNavigationResult["direction"];
  if (key === "Home") { nextIndex = 0; direction = "first"; }
  else if (key === "End") { nextIndex = tabs.length - 1; direction = "last"; }
  else if (key === "ArrowRight") { nextIndex = (currentIndex + 1 + tabs.length) % tabs.length; direction = "next"; }
  else { nextIndex = (currentIndex - 1 + tabs.length) % tabs.length; direction = "previous"; }
  return { tab: tabs[nextIndex], tablist, direction };
}
export const resolveTablistKeydown = resolveTablistNavigation;

/** Optional imperative adapter for App's delegated listener. */
export function handleTablistKeydown(event: KeyboardEvent, target: EventTarget | null = event.target): HTMLElement | undefined {
  const result = resolveTablistNavigation(event, target);
  if (!result) return undefined;
  event.preventDefault();
  result.tab.focus();
  result.tab.click();
  return result.tab;
}
export const moveTablistFocus = handleTablistKeydown;

// Keep these imports/exports exercised by typecheck and expose an easy way for
// callers/tests to inspect the scope-aware signature policy.
export { ALL_NAVIGATION_REGISTRY, shortcutSignature };
