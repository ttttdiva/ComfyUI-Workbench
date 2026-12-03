/** 動画後処理のAPI境界。Reactや表示状態へ依存しない純粋な型・検証。 */
export interface VideoPostProcessSettings {
  frame_interpolation: boolean;
  target_fps: number | null;
  upscale: boolean;
  scale: number | null;
}

export interface VideoPostProcessValidationErrors {
  target_fps?: string;
  scale?: string;
}

export const DEFAULT_VIDEO_POSTPROCESS: VideoPostProcessSettings = Object.freeze({
  frame_interpolation: false,
  target_fps: null,
  upscale: false,
  scale: null,
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** bool/stringを数値へcoerceせず、保存済みpayloadをtyped値へ投影する。 */
export function parseVideoPostProcessSettings(value: unknown): VideoPostProcessSettings | undefined {
  if (value === undefined || value === null) return undefined;
  if (!isRecord(value)) return { ...DEFAULT_VIDEO_POSTPROCESS };
  return {
    frame_interpolation: value.frame_interpolation === true,
    target_fps: finiteNumber(value.target_fps),
    upscale: value.upscale === true,
    scale: finiteNumber(value.scale),
  };
}

export function validateVideoPostProcessSettings(value: VideoPostProcessSettings): VideoPostProcessValidationErrors {
  const errors: VideoPostProcessValidationErrors = {};
  if (value.target_fps !== null && (!Number.isFinite(value.target_fps) || value.target_fps <= 0 || value.target_fps > 120)) {
    errors.target_fps = "FPSは0より大きく120以下の有限数にしてください。";
  } else if (value.frame_interpolation && value.target_fps === null) {
    errors.target_fps = "フレーム補間を使う場合は目標FPSを入力してください。";
  }
  if (value.scale !== null && (!Number.isFinite(value.scale) || value.scale <= 1 || value.scale > 4)) {
    errors.scale = "倍率は1より大きく4以下の有限数にしてください。";
  } else if (value.upscale && value.scale === null) {
    errors.scale = "拡大処理を使う場合は倍率を入力してください。";
  }
  return errors;
}

export const parseVideoPostProcess = parseVideoPostProcessSettings;
export const validateVideoPostProcess = validateVideoPostProcessSettings;
