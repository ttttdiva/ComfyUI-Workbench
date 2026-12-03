import type {
  ImageCommandArgumentKind,
  ImageCommandCategory,
  ImageCommandName,
  ImageCommandRole,
} from "./imageCommandComposer";

export interface ImageCommandDefinition {
  id: ImageCommandName;
  command: ImageCommandName;
  aliases: readonly string[];
  roleId?: ImageCommandRole;
  slotAware?: boolean;
  argumentKind: ImageCommandArgumentKind;
  label: string;
  description: string;
  category: ImageCommandCategory;
  categoryLabel: string;
}

const CATEGORY_LABELS: Record<ImageCommandCategory, string> = {
  "prompt-parts": "Prompt parts",
  "presets-settings": "Presets / settings",
  actions: "Actions",
};

const definition = (
  id: ImageCommandDefinition["id"],
  aliases: readonly string[],
  argumentKind: ImageCommandArgumentKind,
  label: string,
  roleId?: ImageCommandRole,
  slotAware?: boolean,
  options: { description?: string; category?: ImageCommandCategory } = {},
): ImageCommandDefinition => {
  const category = options.category ?? "prompt-parts";
  return Object.freeze({
    id,
    command: id,
    aliases: Object.freeze([...aliases]),
    argumentKind,
    label,
    description: options.description ?? label,
    category,
    categoryLabel: CATEGORY_LABELS[category],
    ...(roleId ? { roleId } : {}),
    ...(slotAware ? { slotAware } : {}),
  });
};

export const IMAGE_COMMAND_REGISTRY: readonly ImageCommandDefinition[] = Object.freeze([
  definition("party", ["/party", "/people", "/人数"], "party-size", "Party size", undefined, undefined, { description: "Set how many people the scene should include." }),
  definition("character", ["/character", "/char", "/キャラ", "/キャラクター"], "slot-and-component", "Character", "character", true, { description: "Add a reusable character from the Prompt Library." }),
  definition("pose", ["/pose", "/ポーズ"], "component", "Pose", "pose", undefined, { description: "Choose a pose that fits the current party size." }),
  definition("outfit", ["/outfit", "/衣装"], "slot-and-component", "Outfit", "outfit", true, { description: "Add an outfit to a party slot." }),
  definition("expression", ["/expression", "/表情"], "slot-and-component", "Expression", "expression", true, { description: "Add an expression to a party slot." }),
  definition("situation", ["/situation", "/scene", "/シチュエーション", "/シチュ"], "component", "Situation", "situation", undefined, { description: "Add a reusable situation or scene prompt." }),
  definition("composition", ["/composition", "/構図"], "component", "Composition", "composition", undefined, { description: "Choose a reusable composition." }),
  definition("background", ["/background", "/背景"], "component", "Background", "background", undefined, { description: "Choose a reusable background." }),
  definition("camera", ["/camera", "/カメラ"], "component", "Camera", "camera", undefined, { description: "Choose a reusable camera setup." }),
  definition("lighting", ["/lighting", "/照明"], "component", "Lighting", "lighting", undefined, { description: "Choose a reusable lighting setup." }),
  definition("snippet", ["/snippet", "/fragment", "/スニペット"], "component", "Snippet", undefined, undefined, { description: "Add a reusable Prompt Library fragment.", category: "prompt-parts" }),
  definition("preset", ["/preset", "/プリセット"], "component", "Preset", undefined, undefined, { description: "Apply a saved generation preset.", category: "presets-settings" }),
  definition("model", ["/model"], "model", "Image model", undefined, undefined, { description: "Choose the server-catalog image model.", category: "presets-settings" }),
  definition("aspect", ["/aspect"], "aspect", "Aspect ratio", undefined, undefined, { description: "Choose an image aspect ratio.", category: "presets-settings" }),
  definition("size", ["/size"], "size", "Image size", undefined, undefined, { description: "Choose an image size preset.", category: "presets-settings" }),
  definition("seed", ["/seed"], "seed", "Seed", undefined, undefined, { description: "Set a deterministic image seed.", category: "presets-settings" }),
  definition("reference", ["/reference"], "reference", "Reference image", undefined, undefined, { description: "Choose or clear a reference image.", category: "presets-settings" }),
  definition("clear", ["/clear"], "clear-target", "Clear", undefined, undefined, { description: "Clear one or all Direct Compose selections.", category: "actions" }),
  definition("swap", ["/swap"], "slot-pair", "Swap slots", undefined, undefined, { description: "Swap all slot-aware selections between two people.", category: "actions" }),
  definition("negative", ["/negative"], "none", "Focus negative prompt", undefined, undefined, { description: "Move focus to the negative prompt.", category: "actions" }),
  definition("positive", ["/positive"], "none", "Focus positive prompt", undefined, undefined, { description: "Move focus back to the positive prompt.", category: "actions" }),
  definition("help", ["/help"], "none", "Command help", undefined, undefined, { description: "Show slash command guidance.", category: "actions" }),
]);

export const IMAGE_COMMAND_REGISTRY_BY_ID: Readonly<Record<ImageCommandName, ImageCommandDefinition>> = Object.freeze(
  Object.fromEntries(IMAGE_COMMAND_REGISTRY.map((item) => [item.id, item])) as Record<ImageCommandName, ImageCommandDefinition>,
);
export const imageCommandRegistry = IMAGE_COMMAND_REGISTRY;
export const imageCommandDefinitions = IMAGE_COMMAND_REGISTRY;
export const slashCommandRegistry = IMAGE_COMMAND_REGISTRY;
export const IMAGE_SLASH_COMMAND_REGISTRY = IMAGE_COMMAND_REGISTRY;
