import type { VideoProfile } from "./api/videoTypes";

export type H3MethodSelection = { method: "h3" | "h3_turbo" | "h3_fast_tail" | "pika_h3_flex" | "unsupported"; hires: boolean; videoVae?: "official" | "seamless_anime" | "unsupported" };

export function h3MethodLabel(method?: string, relay?: boolean): string | undefined {
  if (relay && method !== "h3") return "Unsupported H3 combination";
  if (method === "h3") return relay ? "H3 Relay" : "H3 Standard";
  if (method === "h3_turbo") return "H3 Turbo";
  if (method === "pika_h3_flex") return "Pika H3 Flex";
  if (method === "h3_fast_tail") return "H3 Fast Tail";
  return undefined;
}

export function h3ProfileSelection(profile?: VideoProfile): H3MethodSelection {
  return { method: profile?.generationMethod ?? "h3", hires: profile?.relayHires === true, videoVae: profile?.videoVaeId ?? "official" };
}

export function h3ProfileMatches(profile: VideoProfile, selection: H3MethodSelection): boolean {
  const actual = h3ProfileSelection(profile);
  return actual.method !== "unsupported" && !(actual.hires && actual.method !== "h3") && !(selection.hires && selection.method !== "h3") && actual.method === selection.method && actual.hires === selection.hires && actual.videoVae !== "unsupported" && actual.videoVae === (selection.videoVae ?? "official") && (actual.method !== "h3_turbo" || profile.mode === "T2VA" || profile.mode === "I2VA");
}

export function pikaModelMatches(profile: VideoProfile | undefined, generationModel: string): boolean {
  if (profile?.generationMethod !== "pika_h3_flex") return true;
  return Boolean(profile.modelId && profile.generationModelIds?.length === 1
    && profile.generationModelIds[0] === profile.modelId && generationModel === profile.modelId);
}

/** Auto-selection is intentionally stricter than manual profile selection. */
export function compatibleH3Variants(current: VideoProfile | undefined, profiles: VideoProfile[], selection: H3MethodSelection): VideoProfile[] {
  if (!current?.nativeH3 || current.verifiedCanvasInvalid || current.enabled !== true || current.verification !== "verified" || !current.variantGroup || !/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/.test(current.variantGroup) || !current.mode || selection.method === "unsupported") return [];
  const roles = (profile: VideoProfile): string | undefined => {
    if (!Array.isArray(profile.inputRoles)) return undefined;
    const values = profile.inputRoles.map((item) => [item.role, item.media, item.required === true, item.enabled, item.verification]);
    values.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
    const required = [...(profile.requiredBindingRoles ?? [])].sort();
    const supported = (profile.supportedBindingRoles ?? []).map((item) => typeof item === "string"
      ? [item, null, null, null] : [item.role ?? null, item.media ?? item.mediaType ?? null, item.enabled ?? null, item.verification ?? null]);
    supported.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
    return JSON.stringify({ values, required, supported });
  };
  const currentRoles = roles(current);
  const models = (profile: VideoProfile) => profile.generationModelIds?.length ? JSON.stringify([...profile.generationModelIds].sort()) : undefined;
  const currentModels = models(current);
  if (currentRoles === undefined || !currentModels) return [];
  const sameCanvas = (item: VideoProfile): boolean => {
    const left = current.verifiedCanvas; const right = item.verifiedCanvas;
    if (!left && !right) return true;
    return Boolean(left && right && left.width === right.width && left.height === right.height
      && left.frameCount === right.frameCount && left.fps === right.fps);
  };
  const matches = profiles.filter((item) => item.nativeH3 && !item.verifiedCanvasInvalid && item.variantGroup === current.variantGroup
    && item.mode === current.mode && roles(item) === currentRoles && models(item) === currentModels && sameCanvas(item)
    && item.enabled === true && item.verification === "verified" && h3ProfileMatches(item, selection)
    && pikaModelMatches(item, item.modelId ?? ""));
  return matches;
}

export function uniqueH3Variant(current: VideoProfile | undefined, profiles: VideoProfile[], selection: H3MethodSelection): VideoProfile | undefined {
  const matches = compatibleH3Variants(current, profiles, selection);
  return matches.length === 1 ? matches[0] : undefined;
}


/** Check both saved layouts; malformed explicit values fail closed. */
export function legacyH3UpscaleActive(saved: Record<string, unknown> | undefined): boolean {
  if (!saved) return false;
  const active = (value: unknown): boolean => {
    if (value === undefined || value === false) return false;
    if (value && typeof value === "object" && !Array.isArray(value)) return (value as Record<string, unknown>).enabled !== false;
    return true;
  };
  const controls = saved.workflow_controls;
  const nested = controls && typeof controls === "object" && !Array.isArray(controls)
    ? (controls as Record<string, unknown>).h3_upscale : undefined;
  return active(saved.h3_upscale) || active(nested);
}
