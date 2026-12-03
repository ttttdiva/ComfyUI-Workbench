import type { ProtectedMediaLoader } from "./Gallery";
import { useMaterialAutocomplete } from "./useMaterialAutocomplete";
import type { MaterialBinding } from "./MaterialMentionTextarea";
import type { MaterialMention } from "./api/variationProgramTypes";
import {
  Fragment,
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type ClipboardEventHandler,
  type KeyboardEvent,
  type MutableRefObject,
  type RefObject,
} from "react";
import type { PromptComponent } from "./api/variationProgramTypes";
import { PromptToolsPanel, handlePromptShortcut, usePromptAssistSettings, useTagAutocomplete } from "./PromptAssist";
import { IMAGE_COMMAND_REGISTRY } from "./imageCommandDefinitions";
import {
  EMPTY_IMAGE_COMMAND_DRAFT,
  clearImageCommandDraft,
  isEligibleImageCommandCandidate,
  isImageCommandRole,
  addImageCommandFragment,
  imageCommandCandidatePartySizes,
  normalizeImageCommandCandidate,
  removeImageCommandDirective,
  parseImageCommandTrigger,
  removeImageCommandQuery,
  setImageCommandPartySize,
  swapImageCommandSlots,
  upsertImageCommandDirective,
  type ImageCommandCandidateProjection,
  type ImageCommandCategory,
} from "./imageCommandComposer.ts";
import type {
  ImageCommandComponentRef,
  ImageCommandDirective,
  ImageCommandDraft,
  ImageCommandFragmentRef,
  ImageCommandRole,
  ImageCommandTrigger,
} from "./imageCommandComposer.ts";

/**
 * A small, intentionally provider-agnostic projection of a Prompt Component.
 * The composer snapshots only this projection into Direct Compose state; it
 * never reads or expands a component template in the browser.
 */
export type ImageCommandCandidate = ImageCommandCandidateProjection;

export type ImageCommandCandidateInput = PromptComponent | ImageCommandCandidate;

export interface ImageCommandModelOption {
  id: string;
  label: string;
  disabled?: boolean;
  description?: string;
  value?: string;
  [key: string]: unknown;
}

export interface ImageCommandAction {
  command: string;
  value?: unknown;
  roleId?: ImageCommandRole;
  slotIndex?: number;
  trigger?: ImageCommandTrigger;
}

export interface ImageCommandComposerProps {
  loadAssetMedia?: ProtectedMediaLoader;
  materialBindings?: MaterialBinding[];
  onMaterialBindingsChange?: (bindings: MaterialBinding[]) => void;
  searchMentions?: (query: string) => Promise<MaterialMention[]>;
  onMentionSelected?: (item: MaterialMention) => void;
  /** Controlled positive prompt. `prompt`/`value` are compatibility aliases. */
  positivePrompt?: string;
  prompt?: string;
  value?: string;
  setPositivePrompt?: (value: string) => void;
  onPositivePromptChange?: (value: string) => void;
  onPromptChange?: (value: string) => void;
  onChange?: (value: string) => void;
  /** Controlled Direct Compose draft. */
  draft?: ImageCommandDraft;
  commandDraft?: ImageCommandDraft;
  setDraft?: (draft: ImageCommandDraft) => void;
  onDraftChange?: (draft: ImageCommandDraft) => void;
  /** Active Prompt Components, or already-normalized candidate projections. */
  components?: readonly ImageCommandCandidateInput[];
  candidates?: readonly ImageCommandCandidateInput[];
  componentCandidates?: readonly ImageCommandCandidateInput[];
  loading?: boolean;
  serviceUnavailable?: boolean | string;
  error?: string;
  disabled?: boolean;
  id?: string;
  ariaLabel?: string;
  placeholder?: string;
  maxLength?: number;
  rows?: number;
  onPaste?: ClipboardEventHandler<HTMLTextAreaElement>;
  textareaRef?: RefObject<HTMLTextAreaElement> | MutableRefObject<HTMLTextAreaElement | null>;
  className?: string;
  /** Called for non-component commands (`/model`, `/negative`, ...). */
  onCommandAction?: (action: ImageCommandAction) => void;
  /** Open Studio Help at the Slash Commands section. */
  onOpenHelp?: (topic?: string) => void;
  onFocusNegative?: () => void;
  onFocusPositive?: () => void;
  onGenerate?: () => void;
  onModelChange?: (value: ImageCommandModelOption) => void;
  onAspectChange?: (value: ImageCommandModelOption) => void;
  onSizeChange?: (value: ImageCommandModelOption) => void;
  onSeedChange?: (value: number) => void;
  onReferenceChange?: (value: ImageCommandModelOption | "clear") => void;
  modelOptions?: readonly ImageCommandModelOption[];
  aspectOptions?: readonly ImageCommandModelOption[];
  sizeOptions?: readonly ImageCommandModelOption[];
  referenceOptions?: readonly ImageCommandModelOption[];
  /** Parent integration can provide a custom list of command aliases. */
  commandOptions?: readonly ImageCommandModelOption[];
  /** Saved Generation Presets shown by `/preset`. */
  presetOptions?: readonly ImageCommandModelOption[];
  /** Called after a preset option is selected; resolution remains parent/server-owned. */
  onPresetSelect?: (value: ImageCommandModelOption) => void;
  onPresetChange?: (value: ImageCommandModelOption) => void;
  /** Show the on-demand Prompt Tools toggle (autocomplete is always on when a Tag Dictionary is provided). */
  promptTools?: boolean;
}

type CommandName =
  | "party"
  | "character"
  | "pose"
  | "outfit"
  | "expression"
  | "situation"
  | "composition"
  | "background"
  | "camera"
  | "lighting"
  | "preset"
  | "snippet"
  | "clear"
  | "swap"
  | "model"
  | "aspect"
  | "size"
  | "seed"
  | "reference"
  | "negative"
  | "positive"
  | "help";

type SlotCommand = "character" | "outfit" | "expression";

interface PaletteOption {
  id: string;
  label: string;
  description?: string;
  kind: "command" | "argument" | "candidate" | "action";
  value?: unknown;
  roleId?: ImageCommandRole;
  slotIndex?: number;
  candidate?: ImageCommandCandidate;
  category?: ImageCommandCategory;
}

interface PaletteSession {
  start: number;
  command?: CommandName;
  slotIndex?: number;
}

const COMMANDS: readonly CommandName[] = IMAGE_COMMAND_REGISTRY.map((item) => item.id as CommandName);
const ALIASES: Record<CommandName, readonly string[]> = Object.fromEntries(
  IMAGE_COMMAND_REGISTRY.map((item) => [item.id, item.aliases.map((alias) => alias.replace(/^\//, ""))]),
) as unknown as Record<CommandName, readonly string[]>;

const COMMAND_LABELS: Record<CommandName, string> = {
  party: "Party size",
  character: "Character",
  pose: "Pose",
  outfit: "Outfit",
  expression: "Expression",
  situation: "Situation",
  composition: "Composition",
  background: "Background",
  camera: "Camera",
  lighting: "Lighting",
  preset: "Preset",
  snippet: "Snippet",
  clear: "Clear",
  swap: "Swap slots",
  model: "Image model",
  aspect: "Aspect ratio",
  size: "Image size",
  seed: "Seed",
  reference: "Reference image",
  negative: "Focus negative prompt",
  positive: "Focus positive prompt",
  help: "Command help",
};

const COMMAND_DESCRIPTIONS: Record<CommandName, string> = Object.fromEntries(
  IMAGE_COMMAND_REGISTRY.map((item) => [item.id, item.description]),
) as Record<CommandName, string>;

const COMMAND_CATEGORIES: Record<ImageCommandCategory, string> = {
  "prompt-parts": "Prompt parts",
  "presets-settings": "Presets / settings",
  actions: "Actions",
};

const SLOT_COMMANDS: readonly SlotCommand[] = ["character", "outfit", "expression"];
const COMMON_ROLES: readonly ImageCommandRole[] = ["pose", "situation", "composition", "background", "camera", "lighting"];

function normalizeToken(value: string): string {
  return value.trim().toLocaleLowerCase();
}

function resolveCommand(value: string | undefined): CommandName | undefined {
  const token = normalizeToken(value ?? "");
  if (!token) return undefined;
  return COMMANDS.find((command) => ALIASES[command].some((alias) => normalizeToken(alias) === token));
}

function commandAlias(command: CommandName): string {
  return ALIASES[command][0];
}

function cloneDraft(draft: ImageCommandDraft): ImageCommandDraft {
  return {
    partySize: draft.partySize,
    directives: draft.directives.map((directive) => ({
      ...directive,
      component: { ...directive.component },
    })),
    fragments: (draft.fragments ?? []).map((fragment) => ({
      ...fragment,
      ...(fragment.metadata ? { metadata: { ...fragment.metadata } } : {}),
    })),
  };
}

function candidateMatches(candidate: ImageCommandCandidate, role: ImageCommandRole | undefined, partySize: number, filterText: string, componentKind: "selectable" | "fragment" = "selectable"): boolean {
  return isEligibleImageCommandCandidate(candidate, { componentKind, roleId: role, partySize, filterText });
}

function parseArgs(trigger: ImageCommandTrigger | undefined): string[] {
  if (!trigger) return [];
  if (Array.isArray(trigger.args)) return trigger.args.filter((item): item is string => typeof item === "string");
  const text = typeof trigger.argumentText === "string" ? trigger.argumentText : "";
  return text.trim() ? text.trim().split(/\s+/) : [];
}

function triggerToken(trigger: ImageCommandTrigger | undefined): string {
  return typeof trigger?.commandToken === "string" ? trigger.commandToken : "";
}

function triggerRange(trigger: ImageCommandTrigger | undefined): { start: number; end: number } | undefined {
  if (!trigger) return undefined;
  const start = typeof trigger.start === "number" ? trigger.start : typeof trigger.slashIndex === "number" ? trigger.slashIndex : undefined;
  if (start === undefined) return undefined;
  const end = typeof trigger.end === "number" ? trigger.end : typeof trigger.cursor === "number" ? trigger.cursor : start + (trigger.raw?.length ?? 1);
  return { start, end };
}

function replaceRange(text: string, range: { start: number; end: number }, replacement: string): string {
  return `${text.slice(0, range.start)}${replacement}${text.slice(range.end)}`;
}

function useMergedRef<T>(internal: RefObject<T>, external?: RefObject<T> | MutableRefObject<T | null>): RefObject<T> {
  useEffect(() => {
    if (!external) return;
    (external as MutableRefObject<T | null>).current = internal.current;
  });
  return internal;
}

function roleLabel(role: ImageCommandRole): string {
  return role.charAt(0).toUpperCase() + role.slice(1);
}

/**
 * Keyboard-first slash command owner for the positive prompt.  It is usable
 * standalone and deliberately exposes callbacks rather than reaching into
 * ImageGenerationComposer/provider state.  Parent surfaces may therefore
 * wire model, size, reference and focus actions to their existing handlers.
 */
export function ImageCommandComposer({
  positivePrompt,
  prompt,
  value,
  setPositivePrompt,
  onPositivePromptChange,
  onPromptChange,
  onChange: onPromptValueChange,
  draft,
  commandDraft,
  materialBindings, onMaterialBindingsChange, searchMentions, onMentionSelected, loadAssetMedia,
  setDraft,
  onDraftChange,
  components,
  candidates,
  componentCandidates,
  loading = false,
  serviceUnavailable = false,
  error,
  disabled = false,
  id = "image-positive-prompt",
  ariaLabel = "Positive prompt",
  placeholder = "What should be present in the image? Type / for commands.",
  maxLength,
  rows = 4,
  onPaste,
  textareaRef,
  className,
  onCommandAction,
  onOpenHelp,
  onFocusNegative,
  onFocusPositive,
  onGenerate,
  onModelChange,
  onAspectChange,
  onSizeChange,
  onSeedChange,
  onReferenceChange,
  modelOptions = [],
  aspectOptions = [],
  sizeOptions = [],
  referenceOptions = [],
  commandOptions = [],
  presetOptions = [],
  onPresetSelect,
  onPresetChange,
  promptTools = true,
}: ImageCommandComposerProps) {
  const controlledPrompt = positivePrompt ?? prompt ?? value;
  const [internalPrompt, setInternalPrompt] = useState(controlledPrompt ?? "");
  const currentPrompt = controlledPrompt === undefined ? internalPrompt : controlledPrompt;
  const controlledDraft = draft ?? commandDraft;
  const [internalDraft, setInternalDraft] = useState<ImageCommandDraft>(() => cloneDraft(controlledDraft ?? EMPTY_IMAGE_COMMAND_DRAFT));
  const currentDraft = controlledDraft ?? internalDraft;
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [trigger, setTrigger] = useState<ImageCommandTrigger>();
  const [session, setSession] = useState<PaletteSession>();
  const [activeIndex, setActiveIndex] = useState(0);
  const [composing, setComposing] = useState(false);
  const internalRef = useRef<HTMLTextAreaElement>(null);
  const inputRef = useMergedRef(internalRef, textareaRef);
  const listboxId = useId().replace(/:/g, "");

  useEffect(() => {
    if (controlledPrompt !== undefined) setInternalPrompt(controlledPrompt);
  }, [controlledPrompt]);
  useEffect(() => {
    if (controlledDraft) setInternalDraft(cloneDraft(controlledDraft));
  }, [controlledDraft]);

  const normalizedCandidates = useMemo(
    () => (components ?? candidates ?? componentCandidates ?? []).map(normalizeImageCommandCandidate).filter((item): item is ImageCommandCandidate => Boolean(item)),
    [components, candidates, componentCandidates],
  );

  const updatePrompt = useCallback((next: string) => {
    if (controlledPrompt === undefined) setInternalPrompt(next);
    setPositivePrompt?.(next);
    onPositivePromptChange?.(next);
    onPromptChange?.(next);
    onPromptValueChange?.(next);
  }, [controlledPrompt, onPositivePromptChange, onPromptChange, onPromptValueChange, setPositivePrompt]);

  const { weightSyntax } = usePromptAssistSettings();
  const tagAutocomplete = useTagAutocomplete({ value: currentPrompt, onChange: updatePrompt, textareaRef: internalRef, disabled });
  const materialAutocomplete = useMaterialAutocomplete({ value: currentPrompt, onChange: updatePrompt, textareaRef: internalRef, bindings: materialBindings, onBindingsChange: onMaterialBindingsChange, searchMentions, onMentionSelected, loadAssetMedia });
  const [toolsOpen, setToolsOpen] = useState(false);
  const toolsPanelId = useId().replace(/:/g, "");

  const updateDraft = useCallback((next: ImageCommandDraft) => {
    const copy = cloneDraft(next);
    if (controlledDraft === undefined) setInternalDraft(copy);
    setDraft?.(copy);
    onDraftChange?.(copy);
  }, [controlledDraft, onDraftChange, setDraft]);

  const closePalette = useCallback(() => {
    setPaletteOpen(false);
    setTrigger(undefined);
    setSession(undefined);
    setActiveIndex(0);
  }, []);

  const focusInput = useCallback((position?: number) => {
    const node = inputRef.current;
    if (!node) return;
    node.focus();
    if (position !== undefined) node.setSelectionRange(position, position);
  }, [inputRef]);

  const readTrigger = useCallback((text: string, cursor: number): ImageCommandTrigger | undefined => {
    try {
      return parseImageCommandTrigger(text, cursor);
    } catch {
      // A malformed external projection must not break ordinary prompt entry.
      return undefined;
    }
  }, []);

  const beginPalette = useCallback((nextText: string, cursor: number, allowOpen = true, forceAfterComposition = false) => {
    if (!allowOpen || (composing && !forceAfterComposition)) return;
    const nextTrigger = readTrigger(nextText, cursor);
    if (!nextTrigger || nextTrigger.isActive === false) {
      closePalette();
      return;
    }
    const token = triggerToken(nextTrigger);
    const command = resolveCommand(token);
    const range = triggerRange(nextTrigger);
    if (!range) {
      closePalette();
      return;
    }
    setTrigger(nextTrigger);
    setPaletteOpen(true);
    const sameSession = Boolean(session && session.start === range.start && session.command === command);
    if (!sameSession) setActiveIndex(0);
    setSession(sameSession ? session : { start: range.start, command });
    // Numeric arguments are often typed directly (`/party 2`, `/seed 123`).
    // Keep the matching option active without forcing an extra ArrowDown.
    const args = parseArgs(nextTrigger);
    if (command === "party" && /^[1-3]$/.test(args[0] ?? "")) setActiveIndex(Number(args[0]) - 1);
    if (command === "seed" && Number.isSafeInteger(Number(args[0]))) setActiveIndex(0);
    if (command && SLOT_COMMANDS.includes(command as SlotCommand) && !/^[1-3]$/.test(args[0] ?? "")) {
      const firstEmpty = Array.from({ length: currentDraft.partySize }, (_, index) => index)
        .find((index) => !currentDraft.directives.some((item) => item.roleId === command && item.slotIndex === index));
      if (firstEmpty !== undefined && currentDraft.partySize > 1) setActiveIndex(firstEmpty);
    }
  }, [closePalette, composing, currentDraft.directives, currentDraft.partySize, readTrigger, session]);

  const commitPromptReplacement = useCallback((replacement: string, remove = false) => {
    const sourceText = inputRef.current?.value ?? currentPrompt;
    const sourceCursor = inputRef.current?.selectionStart ?? sourceText.length;
    const activeTrigger = readTrigger(sourceText, sourceCursor) ?? trigger;
    const range = triggerRange(activeTrigger);
    if (!range) return;
    const next = remove ? removeImageCommandQuery(sourceText, activeTrigger!) : replaceRange(sourceText, range, replacement);
    updatePrompt(next);
    closePalette();
    const nextPosition = remove ? range.start : range.start + replacement.length;
    // 復帰待ちの間に入力が進んだ場合、古いcaret位置で新しい入力を壊さない。
    window.requestAnimationFrame(() => { if (inputRef.current?.value === next) focusInput(nextPosition); });
  }, [closePalette, currentPrompt, focusInput, inputRef, readTrigger, trigger, updatePrompt]);

  const upsertDirective = useCallback((roleId: ImageCommandRole, slotIndex: number | undefined, candidate: ImageCommandCandidate) => {
    const partySizes = imageCommandCandidatePartySizes(candidate);
    const component: ImageCommandComponentRef = {
      roleId,
      componentId: candidate.componentId,
      componentRevisionId: candidate.componentRevisionId,
      label: candidate.label,
      namespacePath: candidate.namespacePath ?? "",
      ...(partySizes.length ? { partySizes } : {}),
      ...(candidate.metadata ? { metadata: { ...candidate.metadata } } : {}),
    };
    const next: ImageCommandDirective = { roleId, ...(slotIndex === undefined ? {} : { slotIndex }), component };
    updateDraft(upsertImageCommandDirective(currentDraft, next));
  }, [currentDraft, updateDraft]);

  const addFragment = useCallback((candidate: ImageCommandCandidate) => {
    if (candidate.componentKind !== "fragment" || candidate.status !== "active") return;
    const fragment: ImageCommandFragmentRef = {
      componentId: candidate.componentId,
      componentRevisionId: candidate.componentRevisionId,
      label: candidate.label,
      namespacePath: candidate.namespacePath ?? "",
      componentKind: "fragment",
      ...(candidate.metadata ? { metadata: { ...candidate.metadata } } : {}),
    };
    updateDraft(addImageCommandFragment(currentDraft, fragment));
  }, [currentDraft, updateDraft]);

  const setPartySize = useCallback((partySize: 1 | 2 | 3) => {
    const pose = currentDraft.directives.find((item) => item.roleId === "pose");
    const poseCandidate = normalizedCandidates.find((item) => item.componentId === pose?.component.componentId);
    updateDraft(setImageCommandPartySize(currentDraft, partySize, {
      posePartySizes: poseCandidate ? imageCommandCandidatePartySizes(poseCandidate) : undefined,
      poseComponent: pose?.component,
    }));
  }, [currentDraft, normalizedCandidates, updateDraft]);

  const clearRole = useCallback((roleId: ImageCommandRole, slotIndex?: number) => {
    updateDraft(removeImageCommandDirective(currentDraft, roleId, slotIndex));
  }, [currentDraft, updateDraft]);

  const swapSlots = useCallback((left: number, right: number) => {
    updateDraft(swapImageCommandSlots(currentDraft, left, right));
  }, [currentDraft, updateDraft]);

  const action = useCallback((command: CommandName, value?: unknown, roleId?: ImageCommandRole, slotIndex?: number) => {
    const payload = { command, value, roleId, slotIndex, trigger } satisfies ImageCommandAction;
    onCommandAction?.(payload);
    if (command === "negative") onFocusNegative?.();
    if (command === "positive") onFocusPositive?.();
    if (command === "help") onOpenHelp?.("slash-commands");
    if (command === "model" && value && typeof value === "object") onModelChange?.(value as ImageCommandModelOption);
    if (command === "aspect" && value && typeof value === "object") onAspectChange?.(value as ImageCommandModelOption);
    if (command === "size" && value && typeof value === "object") onSizeChange?.(value as ImageCommandModelOption);
    if (command === "reference" && (value === "clear" || (value && typeof value === "object"))) onReferenceChange?.(value as ImageCommandModelOption | "clear");
    if (command === "seed" && typeof value === "number") onSeedChange?.(value);
  }, [onAspectChange, onCommandAction, onFocusNegative, onFocusPositive, onModelChange, onOpenHelp, onReferenceChange, onSeedChange, onSizeChange, trigger]);

  const options = useMemo<PaletteOption[]>(() => {
    const token = triggerToken(trigger);
    const command = session?.command ?? resolveCommand(token);
    const args = parseArgs(trigger);
    const textFilter = args.filter((arg, index) => !(index === 0 && /^(?:[1-3])$/.test(arg) && command && SLOT_COMMANDS.includes(command as SlotCommand))).join(" ");
    if (!command) {
      const filter = normalizeToken(token);
      const custom = commandOptions.map((option) => ({ id: `custom-${option.id}`, label: option.label, description: option.description, kind: "command" as const, value: option }));
      const standard = COMMANDS.filter((item) => !filter || ALIASES[item].some((alias) => normalizeToken(alias).startsWith(filter))).map((item) => {
        const definition = IMAGE_COMMAND_REGISTRY.find((candidate) => candidate.id === item);
        return {
          id: `command-${item}`,
          label: `/${commandAlias(item)} · ${COMMAND_LABELS[item]}`,
          description: COMMAND_DESCRIPTIONS[item] || ALIASES[item].slice(1).map((alias) => `/${alias}`).join(", "),
          kind: "command" as const,
          value: item,
          ...(definition ? { category: definition.category } : {}),
        };
      });
      return [...standard, ...custom];
    }
    if (command === "party") return ([1, 2, 3] as const).map((size) => ({ id: `party-${size}`, label: `${size} ${size === 1 ? "person" : "people"}`, description: size === currentDraft.partySize ? "Current party size" : undefined, kind: "argument" as const, value: size }));
    if (SLOT_COMMANDS.includes(command as SlotCommand)) {
      const selectedSlot = session?.slotIndex ?? (/^[1-3]$/.test(args[0] ?? "") ? Number(args[0]) - 1 : undefined);
      if (selectedSlot === undefined && currentDraft.partySize > 1) return Array.from({ length: currentDraft.partySize }, (_, slotIndex) => ({ id: `${command}-slot-${slotIndex}`, label: `${roleLabel(command as ImageCommandRole)} ${slotIndex + 1}`, description: `Choose ${roleLabel(command as ImageCommandRole).toLocaleLowerCase()} for slot ${slotIndex + 1}`, kind: "argument" as const, roleId: command as ImageCommandRole, slotIndex, value: slotIndex }));
      const role = command as ImageCommandRole;
      return normalizedCandidates.filter((candidate) => candidateMatches(candidate, role, currentDraft.partySize, textFilter, "selectable")).map((candidate) => ({ id: `${command}-${candidate.componentId}-${candidate.componentRevisionId}`, label: candidate.label, description: [candidate.namespacePath, roleLabel(role), "Selectable"].filter(Boolean).join(" · "), kind: "candidate" as const, roleId: role, ...(currentDraft.partySize > 1 ? { slotIndex: selectedSlot ?? 0 } : {}), candidate }));
    }
    if (COMMON_ROLES.includes(command as ImageCommandRole)) {
      const role = command as ImageCommandRole;
      return normalizedCandidates.filter((candidate) => candidateMatches(candidate, role, currentDraft.partySize, textFilter, "selectable")).map((candidate) => ({ id: `${command}-${candidate.componentId}-${candidate.componentRevisionId}`, label: candidate.label, description: [candidate.namespacePath, roleLabel(role), "Selectable"].filter(Boolean).join(" · "), kind: "candidate" as const, roleId: role, candidate }));
    }
    if (command === "snippet") {
      return normalizedCandidates.filter((candidate) => candidateMatches(candidate, undefined, currentDraft.partySize, textFilter, "fragment")).map((candidate) => ({ id: `snippet-${candidate.componentId}-${candidate.componentRevisionId}`, label: candidate.label, description: [candidate.namespacePath, "Snippet", "fragment"].filter(Boolean).join(" · "), kind: "candidate" as const, candidate }));
    }
    if (command === "preset") {
      const filter = textFilter.trim().toLocaleLowerCase();
      return presetOptions.filter((option) => !option.disabled && (!filter || `${option.label} ${option.id} ${option.description ?? ""}`.toLocaleLowerCase().includes(filter))).map((option) => ({ id: `preset-${option.id}`, label: option.label, description: option.description ?? "Saved generation settings", kind: "argument" as const, value: option, category: "presets-settings" as const }));
    }
    if (command === "clear") {
      const requested = normalizeToken(args[0] ?? "");
      const role = resolveCommand(requested) as ImageCommandRole | undefined;
      if (role && isImageCommandRole(role) && !SLOT_COMMANDS.includes(role as SlotCommand) && args.length >= 1) return [{ id: `clear-${role}`, label: roleLabel(role), kind: "argument" as const, value: role, roleId: role }];
      if (role && SLOT_COMMANDS.includes(role as SlotCommand) && args[1] && /^[1-3]$/.test(args[1])) return [{ id: `clear-${role}-${args[1]}`, label: `${roleLabel(role)} ${args[1]}`, kind: "argument" as const, value: { role, slotIndex: Number(args[1]) - 1 }, roleId: role, slotIndex: Number(args[1]) - 1 }];
      if (role && SLOT_COMMANDS.includes(role as SlotCommand) && currentDraft.partySize > 1 && args.length < 2) return [{ id: "clear-all-role", label: `All ${roleLabel(role)} slots`, kind: "argument" as const, value: { role, all: true }, roleId: role }, ...Array.from({ length: currentDraft.partySize }, (_, slotIndex) => ({ id: `clear-${role}-${slotIndex}`, label: `${roleLabel(role)} ${slotIndex + 1}`, kind: "argument" as const, value: { role, slotIndex }, roleId: role, slotIndex }))];
      return [{ id: "clear-all", label: "All Direct Compose directives", kind: "argument" as const, value: "all" }, ...COMMON_ROLES.map((role) => ({ id: `clear-${role}`, label: roleLabel(role), kind: "argument" as const, value: role, roleId: role })), ...SLOT_COMMANDS.map((role) => ({ id: `clear-${role}`, label: roleLabel(role), kind: "argument" as const, value: role, roleId: role }))];
    }
    if (command === "swap") {
      if (currentDraft.partySize < 2) return [{ id: "swap-unavailable", label: "Swap requires at least two people", description: "Increase party size first", kind: "action" as const }];
      const left = Number(args[0]); const right = Number(args[1]);
      if (Number.isInteger(left) && Number.isInteger(right) && left >= 1 && right >= 1 && left <= currentDraft.partySize && right <= currentDraft.partySize) return [{ id: `swap-${left}-${right}`, label: `Swap ${left} ↔ ${right}`, kind: "argument" as const, value: { left: left - 1, right: right - 1 } }];
      return Array.from({ length: currentDraft.partySize }, (_, leftIndex) => Array.from({ length: currentDraft.partySize - leftIndex - 1 }, (_, offset) => { const rightIndex = leftIndex + offset + 1; return { id: `swap-${leftIndex}-${rightIndex}`, label: `Swap ${leftIndex + 1} ↔ ${rightIndex + 1}`, kind: "argument" as const, value: { left: leftIndex, right: rightIndex } }; })).flat();
    }
    if (command === "model") return modelOptions.filter((option) => !option.disabled).map((option) => ({ id: `model-${option.id}`, label: option.label, description: option.description, kind: "argument" as const, value: option }));
    if (command === "aspect") return aspectOptions.filter((option) => !option.disabled).map((option) => ({ id: `aspect-${option.id}`, label: option.label, description: option.description, kind: "argument" as const, value: option }));
    if (command === "size") return sizeOptions.filter((option) => !option.disabled).map((option) => ({ id: `size-${option.id}`, label: option.label, description: option.description, kind: "argument" as const, value: option }));
    if (command === "reference") return [{ id: "reference-clear", label: "Clear references", kind: "argument" as const, value: "clear" }, ...referenceOptions.map((option) => ({ id: `reference-${option.id}`, label: option.label, description: option.description, kind: "argument" as const, value: option }))];
    if (command === "seed") {
      const seed = Number(args[0]);
      return Number.isSafeInteger(seed) && seed >= 0 ? [{ id: `seed-${seed}`, label: `Use seed ${seed}`, kind: "argument" as const, value: seed }] : [{ id: "seed-help", label: "Enter a non-negative integer seed", kind: "action" as const }];
    }
    if (command === "help") return COMMANDS.map((item) => ({ id: `help-${item}`, label: `/${commandAlias(item)} · ${COMMAND_LABELS[item]}`, description: COMMAND_DESCRIPTIONS[item] || ALIASES[item].slice(1).map((alias) => `/${alias}`).join(", "), kind: "action" as const, value: item }));
    if (command === "negative" || command === "positive") return [{ id: `focus-${command}`, label: COMMAND_LABELS[command], kind: "action" as const, value: command }];
    return [{ id: `${command}-unavailable`, label: `${COMMAND_LABELS[command]} is handled by the parent`, kind: "action" as const, value: undefined }];
  }, [aspectOptions, commandOptions, currentDraft.partySize, modelOptions, normalizedCandidates, presetOptions, referenceOptions, session, sizeOptions, trigger]);

  useEffect(() => {
    setActiveIndex((index) => options.length ? Math.min(index, options.length - 1) : 0);
  }, [options.length]);

  const commitOption = useCallback((option: PaletteOption | undefined) => {
    if (!option) return;
    const command = session?.command ?? resolveCommand(triggerToken(trigger));
    const args = parseArgs(trigger);
    if (!command) {
      const nextCommand = typeof option.value === "string" ? resolveCommand(option.value) : undefined;
      if (nextCommand) {
        const range = triggerRange(trigger);
        if (range) {
          const replacement = `/${commandAlias(nextCommand)} `;
          const nextText = replaceRange(currentPrompt, range, replacement);
          updatePrompt(nextText);
          const nextTrigger = readTrigger(nextText, range.start + replacement.length);
          setTrigger(nextTrigger);
          setSession({ start: range.start, command: nextCommand });
          setActiveIndex(0);
          window.requestAnimationFrame(() => { if (inputRef.current?.value === nextText) focusInput(range.start + replacement.length); });
        }
      }
      return;
    }
    if (command === "party" && typeof option.value === "number") {
      const typed = Number(args[0]);
      const requested = Number.isInteger(typed) && typed >= 1 && typed <= 3 ? typed : option.value;
      setPartySize(Math.max(1, Math.min(3, Math.floor(requested))) as 1 | 2 | 3);
      commitPromptReplacement("", true);
      return;
    }
    if (SLOT_COMMANDS.includes(command as SlotCommand) && option.kind === "argument" && typeof option.slotIndex === "number") {
      const range = triggerRange(trigger);
      if (!range) return;
      const explicitSlot = /^[1-3]$/.test(args[0] ?? "") ? Number(args[0]) - 1 : undefined;
      const implicitSlot = explicitSlot === undefined
        ? Array.from({ length: currentDraft.partySize }, (_, index) => index).find((index) => !currentDraft.directives.some((item) => item.roleId === command && item.slotIndex === index))
        : undefined;
      const resolvedSlot = explicitSlot ?? implicitSlot ?? option.slotIndex;
      const replacement = `/${commandAlias(command)} ${resolvedSlot + 1} `;
      const nextText = replaceRange(currentPrompt, range, replacement);
      updatePrompt(nextText);
      const nextTrigger = readTrigger(nextText, range.start + replacement.length);
      setTrigger(nextTrigger);
      setSession({ start: range.start, command, slotIndex: resolvedSlot });
      setActiveIndex(0);
      window.requestAnimationFrame(() => { if (inputRef.current?.value === nextText) focusInput(range.start + replacement.length); });
      return;
    }
    if (command === "snippet" && option.kind === "candidate" && option.candidate) {
      addFragment(option.candidate);
      commitPromptReplacement("", true);
      return;
    }
    if (option.kind === "candidate" && option.candidate && option.roleId) {
      upsertDirective(option.roleId, option.slotIndex, option.candidate);
      commitPromptReplacement("", true);
      return;
    }
    if (command === "preset" && option.value && typeof option.value === "object") {
      const preset = option.value as ImageCommandModelOption;
      onPresetSelect?.(preset);
      onPresetChange?.(preset);
      action(command, preset);
      commitPromptReplacement("", true);
      return;
    }
    if (command === "clear") {
      if (option.value === "all") updateDraft(clearImageCommandDraft(currentDraft, "all"));
      else if (option.value && typeof option.value === "object" && "role" in option.value) {
        const target = option.value as { role: ImageCommandRole; slotIndex?: number; all?: boolean };
        clearRole(target.role, target.all ? undefined : target.slotIndex);
      } else if (typeof option.value === "string") clearRole(option.value as ImageCommandRole);
      commitPromptReplacement("", true);
      return;
    }
    if (command === "swap" && option.value && typeof option.value === "object") {
      const target = option.value as { left: number; right: number };
      swapSlots(target.left, target.right);
      commitPromptReplacement("", true);
      return;
    }
    if (command === "help" && typeof option.value === "string") action(command, option.value);
    else if (command === "negative" || command === "positive") action(command, option.value);
    else if (command === "model" || command === "aspect" || command === "size" || command === "reference") action(command, option.value);
    else if (command === "seed") {
      const typed = Number(args[0]);
      action(command, Number.isSafeInteger(typed) && typed >= 0 ? typed : option.value);
    }
    commitPromptReplacement("", true);
  }, [action, addFragment, clearRole, commitPromptReplacement, currentDraft, currentPrompt, focusInput, inputRef, onPresetChange, onPresetSelect, readTrigger, session, setPartySize, swapSlots, trigger, updateDraft, updatePrompt, upsertDirective]);

  const handleChange = useCallback((event: ChangeEvent<HTMLTextAreaElement>) => {
    const nextText = event.target.value;
    updatePrompt(nextText);
    const cursor = event.target.selectionStart ?? nextText.length;
    const imeComposing = Boolean((event.nativeEvent as unknown as { isComposing?: boolean }).isComposing);
    beginPalette(nextText, cursor, !imeComposing);
    materialAutocomplete.refresh(nextText, cursor, imeComposing || composing);
    tagAutocomplete.refresh(nextText, cursor, imeComposing || composing);
  }, [beginPalette, tagAutocomplete, materialAutocomplete, composing, updatePrompt]);

  const onKeyDown = useCallback((event: KeyboardEvent<HTMLTextAreaElement>) => {
    const ime = composing || Boolean((event.nativeEvent as unknown as { isComposing?: boolean }).isComposing) || event.keyCode === 229;
    if (ime) return;
    if (!paletteOpen && materialAutocomplete.onKeyDown(event)) return;
    if (!paletteOpen && tagAutocomplete.onKeyDown(event)) return;
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      onGenerate?.();
      return;
    }
    if (!paletteOpen) {
      handlePromptShortcut(event, currentPrompt, updatePrompt, weightSyntax);
      return;
    }
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      closePalette();
      return;
    }
    if (event.key === "ArrowDown" || event.key === "ArrowUp" || event.key === "Home" || event.key === "End") {
      if (!options.length) return;
      event.preventDefault();
      if (event.key === "ArrowDown") setActiveIndex((index) => (index + 1) % options.length);
      if (event.key === "ArrowUp") setActiveIndex((index) => (index - 1 + options.length) % options.length);
      if (event.key === "Home") setActiveIndex(0);
      if (event.key === "End") setActiveIndex(options.length - 1);
      return;
    }
    if (event.key === "Tab" && event.shiftKey && session?.slotIndex !== undefined) {
      event.preventDefault();
      event.stopPropagation();
      setSession({ start: session.start, command: session.command });
      setActiveIndex(0);
      return;
    }
    if (event.key === "Enter" || event.key === "Tab") {
      if (!options.length) return;
      event.preventDefault();
      event.stopPropagation();
      commitOption(options[activeIndex] ?? options[0]);
      return;
    }
  }, [activeIndex, closePalette, commitOption, composing, currentPrompt, onGenerate, options, paletteOpen, session, tagAutocomplete, materialAutocomplete, updatePrompt, weightSyntax]);

  const onCompositionStart = useCallback(() => setComposing(true), []);
  const onCompositionEnd = useCallback((event: React.CompositionEvent<HTMLTextAreaElement>) => {
    setComposing(false);
    const cursor = event.currentTarget.selectionStart && event.currentTarget.selectionStart > 0
      ? event.currentTarget.selectionStart
      : event.currentTarget.value.length;
    beginPalette(event.currentTarget.value, cursor, true, true);
    materialAutocomplete.refresh(event.currentTarget.value, cursor);
    tagAutocomplete.refresh(event.currentTarget.value, cursor);
  }, [beginPalette, tagAutocomplete, materialAutocomplete]);

  const removeDirective = useCallback((index: number) => {
    updateDraft({ ...currentDraft, directives: currentDraft.directives.filter((_, itemIndex) => itemIndex !== index) });
  }, [currentDraft, updateDraft]);

  const removeFragment = useCallback((index: number) => {
    const fragment = currentDraft.fragments?.[index];
    if (!fragment) return;
    // Remove exactly one occurrence so insertion order and any allowed
    // duplicate fragments remain stable.
    const fragments = (currentDraft.fragments ?? []).filter((_, itemIndex) => itemIndex !== index);
    updateDraft({ ...currentDraft, fragments });
  }, [currentDraft, updateDraft]);

  const chipLabel = (directive: ImageCommandDirective): string => {
    const slot = directive.slotIndex === undefined ? "" : ` ${directive.slotIndex + 1}`;
    return `${roleLabel(directive.roleId)}${slot}: ${directive.component.label}`;
  };

  const listboxOptions = useMemo(() => paletteOpen ? options : [], [options, paletteOpen]);
  const groupedListboxOptions = useMemo(() => {
    let previousCategory: ImageCommandCategory | undefined;
    return listboxOptions.map((option, index) => {
      const category = option.category;
      const showHeading = Boolean(category && category !== previousCategory);
      previousCategory = category;
      return { option, index, category, showHeading };
    });
  }, [listboxOptions]);
  const unavailableMessage = typeof serviceUnavailable === "string" ? serviceUnavailable : serviceUnavailable ? "Prompt Component service is unavailable." : undefined;

  return <div className={`image-command-composer${className ? ` ${className}` : ""}`}>
    {unavailableMessage && <div className="image-command-status" role="status">{unavailableMessage}</div>}
    <div className="image-command-input-shell" role="combobox" aria-label={ariaLabel} aria-haspopup="listbox" aria-expanded={paletteOpen} aria-controls={paletteOpen ? listboxId : undefined} aria-activedescendant={paletteOpen && listboxOptions.length ? `${listboxId}-option-${activeIndex}` : undefined}>
      <textarea
        ref={inputRef}
        id={id}
        aria-label={ariaLabel}
        aria-autocomplete="list"
        aria-haspopup="listbox"
        aria-expanded={paletteOpen || materialAutocomplete.open || tagAutocomplete.open}
        aria-controls={paletteOpen ? listboxId : materialAutocomplete.open ? materialAutocomplete.id : tagAutocomplete.inputProps["aria-controls"]}
        aria-activedescendant={paletteOpen && listboxOptions.length ? `${listboxId}-option-${activeIndex}` : materialAutocomplete.open ? (materialAutocomplete.active !== undefined ? `${materialAutocomplete.id}-${materialAutocomplete.active}` : undefined) : tagAutocomplete.inputProps["aria-activedescendant"]}
        aria-keyshortcuts="Control+J Control+Enter Meta+Enter"
        data-studio-shortcut-target="prompt"
        className="image-generation-prompt image-command-input"
        value={currentPrompt}
        onChange={handleChange}
        onKeyDown={onKeyDown}
        onCompositionStart={onCompositionStart}
        onCompositionEnd={onCompositionEnd}
        onFocus={() => { if (onFocusPositive) onFocusPositive(); }}
        onBlur={() => { tagAutocomplete.close(); materialAutocomplete.close(); }}
        disabled={disabled}
        placeholder={placeholder}
        maxLength={maxLength}
        rows={rows}
        onPaste={onPaste}
      />
      {!paletteOpen && materialAutocomplete.popup}
      {!paletteOpen && !materialAutocomplete.open && tagAutocomplete.popup}
    </div>
    {promptTools && <div className="prompt-assist-actions"><button type="button" className="text-button tiny prompt-tools-toggle" aria-expanded={toolsOpen} aria-controls={toolsOpen ? toolsPanelId : undefined} disabled={disabled} onClick={() => setToolsOpen((open) => !open)}>{toolsOpen ? "Hide edit tools" : "Edit tools"}</button></div>}
    {promptTools && toolsOpen && <div id={toolsPanelId}><PromptToolsPanel value={currentPrompt} onChange={updatePrompt} textareaRef={internalRef} label={ariaLabel} onClose={() => setToolsOpen(false)} /></div>}
    <div className="image-command-chips" aria-label="Active Direct Compose components">
      {currentDraft.partySize > 1 && <span className="image-command-chip party-chip">Party: {currentDraft.partySize}</span>}
      {currentDraft.directives.map((directive, index) => <span className="image-command-chip" key={`${directive.roleId}-${directive.slotIndex ?? "common"}-${directive.component.componentRevisionId}`}>
        <span>{chipLabel(directive)}</span>
        <button type="button" className="icon-button" aria-label={`Remove ${chipLabel(directive)}`} onClick={() => removeDirective(index)}>×</button>
      </span>)}
      {(currentDraft.fragments ?? []).map((fragment, index) => <span className="image-command-chip snippet-chip" key={`snippet-${fragment.componentId}-${fragment.componentRevisionId}-${index}`}>
        <span>Snippet: {fragment.label}</span>
        <button type="button" className="icon-button" aria-label={`Remove Snippet: ${fragment.label}`} onClick={() => removeFragment(index)}>×</button>
      </span>)}
    </div>
    {paletteOpen && <div className="image-command-palette" id={listboxId} role="listbox" aria-label="Slash command options">
      {loading && <div className="image-command-status" role="status">Loading command options…</div>}
      {!loading && unavailableMessage && <div className="image-command-status" role="status">{unavailableMessage}</div>}
      {!loading && !unavailableMessage && listboxOptions.length === 0 && <div className="image-command-status" role="status">No command options match this query.</div>}
      {!loading && !unavailableMessage && groupedListboxOptions.map(({ option, index, category, showHeading }) => <Fragment key={option.id}>
        {showHeading && category && <div className="image-command-category" aria-hidden="true">{COMMAND_CATEGORIES[category]}</div>}
        <div
          id={`${listboxId}-option-${index}`}
          role="option"
          aria-selected={index === activeIndex}
          className={index === activeIndex ? "image-command-option active" : "image-command-option"}
          onMouseDown={(event) => event.preventDefault()}
          onClick={() => commitOption(option)}
        >
          <span className="image-command-option-label">{option.label}</span>
          {option.description && <small>{option.description}</small>}
        </div>
      </Fragment>)}
    </div>}
    <span className="sr-only" aria-live="polite">{paletteOpen ? `${listboxOptions.length} command option${listboxOptions.length === 1 ? "" : "s"}` : ""}</span>
    {error && <p className="form-error" role="alert">{error}</p>}
  </div>;
}

export default ImageCommandComposer;
