import { Field, NumberInput } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import {
  DEFAULT_VIDEO_POSTPROCESS,
  parseVideoPostProcessSettings,
  validateVideoPostProcessSettings,
  type VideoPostProcessSettings,
  type VideoPostProcessValidationErrors,
} from "./api/videoPostprocess";

/** API/workerへ渡す動画後処理のtyped app field。文字列やpathは含めない。 */
export type VideoPostProcessValue = VideoPostProcessSettings;
export type VideoPostProcessErrors = VideoPostProcessValidationErrors;
export type { VideoPostProcessSettings, VideoPostProcessValidationErrors } from "./api/videoPostprocess";

export interface VideoPostProcessControlsProps {
  /** 新しいapp field: postprocess={frame_interpolation,target_fps,upscale,scale} */
  postprocess: VideoPostProcessValue;
  onChange: (postprocess: VideoPostProcessValue) => void;
  disabled?: boolean;
  available?: boolean;
  unavailableReason?: string;
  idPrefix?: string;
}

export { DEFAULT_VIDEO_POSTPROCESS };
export function parseVideoPostProcessValue(value: unknown): VideoPostProcessValue {
  return parseVideoPostProcessSettings(value) ?? { ...DEFAULT_VIDEO_POSTPROCESS };
}
export const validateVideoPostProcessValue = validateVideoPostProcessSettings;
export const parseVideoPostProcess = parseVideoPostProcessValue;
export const validateVideoPostProcess = validateVideoPostProcessSettings;

function inputNumber(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const parsed = Number(trimmed);
  return Number.isFinite(parsed) ? parsed : null;
}

export function VideoPostProcessControls({ postprocess, onChange, disabled = false, available = true, unavailableReason, idPrefix = "video-postprocess" }: VideoPostProcessControlsProps) {
  const errors = validateVideoPostProcessSettings(postprocess);
  const enabled = postprocess.frame_interpolation || postprocess.upscale;
  const unavailable = enabled && !available;
  const update = (patch: Partial<VideoPostProcessValue>) => onChange({ ...postprocess, ...patch });
  const fpsId = `${idPrefix}-target-fps`;
  const scaleId = `${idPrefix}-scale`;

  return (
    <section className="video-postprocess-controls panel-card" aria-labelledby={`${idPrefix}-heading`}>
      <div className="llm-card-heading">
        <div>
          <p className="eyebrow">動画 / 後処理</p>
          <h2 id={`${idPrefix}-heading`}>動画後処理 <InlineHelp label="動画後処理"><p>生成済み動画へCPUベースのFFmpeg処理を追加します。既定値はすべてOFFです。</p><p>フレーム補間はminterpolate、upscaleはLanczosのリサイズで、AIモデルによるupscaleではありません。</p></InlineHelp></h2>
        </div>
        <span className="status-badge quiet">任意・既定OFF</span>
      </div>
      {unavailable && <p className="form-hint" role="alert">{unavailableReason ?? "このprofileでは動画後処理を利用できません。"}</p>}
      <div className="video-control-grid">
        <div className="video-postprocess-toggle-row">
          <label className="checkbox-field" htmlFor={`${idPrefix}-interpolation`}>
            <input
              id={`${idPrefix}-interpolation`}
              type="checkbox"
              checked={postprocess.frame_interpolation}
              disabled={disabled}
              onChange={(event) => update({ frame_interpolation: event.currentTarget.checked })}
            />
            フレーム補間
          </label>
          <InlineHelp label="フレーム補間"><p>FFmpegのminterpolateで目標FPSへ補間します。sourceの前後を一時的にpaddingし、測定した元durationへtrimします。</p></InlineHelp>
        </div>
        <Field label="目標FPS" htmlFor={fpsId} error={errors.target_fps}>
          <NumberInput
            id={fpsId}
            min={1}
            max={120}
            step={1}
            value={postprocess.target_fps ?? ""}
            disabled={disabled}
            onChange={(event) => update({ target_fps: inputNumber(event.currentTarget.value) })}
          />
        </Field>
        <div className="video-postprocess-toggle-row">
          <label className="checkbox-field" htmlFor={`${idPrefix}-upscale`}>
            <input
              id={`${idPrefix}-upscale`}
              type="checkbox"
              checked={postprocess.upscale}
              disabled={disabled}
              onChange={(event) => update({ upscale: event.currentTarget.checked })}
            />
            Lanczos拡大
          </label>
          <InlineHelp label="Lanczos拡大"><p>FFmpeg scale filterのLanczos resampleで寸法だけを拡大します。AIモデルや学習済み重みは使いません。</p></InlineHelp>
        </div>
        <Field label="拡大倍率" htmlFor={scaleId} error={errors.scale}>
          <NumberInput
            id={scaleId}
            min={1.01}
            max={4}
            step={0.5}
            value={postprocess.scale ?? ""}
            disabled={disabled}
            onChange={(event) => update({ scale: inputNumber(event.currentTarget.value) })}
          />
        </Field>
      </div>
    </section>
  );
}

export default VideoPostProcessControls;
