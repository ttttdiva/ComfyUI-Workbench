import { useEffect, useMemo, useState } from "react";
import { useProtectedMedia, type GalleryMediaItem, type ProtectedMediaLoader } from "./Gallery";
import { VideoFrameEditor, type VideoFrameEditHandler } from "./VideoFrameEditor";
import type { CreationArtifact, CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { VideoApiClient, VideoOutput } from "./api/videoTypes";
import type { Ref } from "react";
import { ImageMaskEditor, type ImageMaskEditorHandle } from "./components/ImageMaskEditor";
import { useLocale } from "./i18n";
import { InlineHelp } from "./components/ui";
import { EmptyState } from "./StudioPrimitives";

const SUCCESS_STATUSES = new Set(["succeeded", "validated", "applied", "edited"]);

export type MediaStageZoom = "fit" | "actual";

export function isSuccessfulCreationOutput(output?: CreationArtifactOutput): output is CreationArtifactOutput {
  return Boolean(output && SUCCESS_STATUSES.has(output.status));
}

/** Keep the last successful projection when a later Run is queued or failed. */
export function stickySuccessfulOutput(artifact?: CreationArtifact, remembered?: CreationArtifactOutput): CreationArtifactOutput | undefined {
  const latest = artifact?.latestOutput;
  if (isSuccessfulCreationOutput(latest)) return latest;
  if (remembered && artifact && remembered.media === artifact.media) return remembered;
  return undefined;
}

export function creationOutputAsGalleryItem(output: CreationArtifactOutput, media: "image" | "video"): GalleryMediaItem {
  return {
    id: "media-stage-latest-output",
    title: output.label ?? (media === "video" ? "Video output" : "Image output"),
    label: output.label ?? (media === "video" ? "Video output" : "Image output"),
    mediaType: media === "video" ? "video" : "picture",
    mimeType: output.mimeType,
    contentUrl: output.assetRoute,
    posterUrl: output.posterRoute,
    outputVersionId: output.outputVersionId,
    assetId: output.assetId,
    width: output.width,
    height: output.height,
    durationMs: output.durationMs,
    createdAt: output.createdAt,
  };
}

export interface MediaStageProps {
  onVideoFrameEdit?: VideoFrameEditHandler;
  previewOutput?: CreationArtifactOutput;
  media: "image" | "video";
  artifact?: CreationArtifact;
  loadAssetMedia?: ProtectedMediaLoader;
  videoApiClient?: VideoApiClient;
  projectScopeKey?: string;
  zoom?: MediaStageZoom;
  scale?: number;
  inpaintOpen?: boolean;
  inpaintDisabled?: boolean;
  maskEditorRef?: Ref<ImageMaskEditorHandle>;
  initialMaskURL?: string;
  onMaskDirtyChange?: (dirty: boolean) => void;
  emptyCopy?: string;
}

function StageImage({ output, loadAssetMedia }: { output: CreationArtifactOutput; loadAssetMedia?: ProtectedMediaLoader }) {
  const media = useProtectedMedia(output.assetRoute, loadAssetMedia);
  const [failed, setFailed] = useState(false);
  if (media.loading) return <p role="status">Previewを読み込んでいます。</p>;
  if (media.error || failed) return <div role="status">Previewを取得できません。<button className="secondary-button" onClick={() => { setFailed(false); media.retry(); }}>Retry media</button></div>;
  return <img className="media-stage-image" src={media.url ?? output.assetRoute} alt={output.label ?? "Image output"} onError={() => setFailed(true)} />;
}

export function MediaStage({
  onVideoFrameEdit,
  media,
  artifact,
  previewOutput,
  loadAssetMedia,
  videoApiClient,
  projectScopeKey,
  zoom = "fit",
  scale = 1,
  inpaintOpen = false,
  inpaintDisabled = false,
  maskEditorRef,
  initialMaskURL,
  onMaskDirtyChange,
  emptyCopy,
}: MediaStageProps) {
  const { t } = useLocale();
  const [remembered, setRemembered] = useState<CreationArtifactOutput>();
  const artifactKey = artifact ? `${artifact.id}:${artifact.media}` : "";

  useEffect(() => {
    setRemembered(undefined);
  }, [artifactKey]);

  useEffect(() => {
    if (isSuccessfulCreationOutput(artifact?.latestOutput)) setRemembered(artifact.latestOutput);
  }, [artifact?.latestOutput]);

  const output = useMemo(() => previewOutput ?? stickySuccessfulOutput(artifact, remembered), [artifact, remembered, previewOutput]);
  const outputKey = `${projectScopeKey ?? ""}:${output?.runId ?? ""}:${output?.outputVersionId ?? ""}:${output?.assetId ?? ""}:${output?.checksum ?? ""}`;
  const [lookup, setLookup] = useState<{ key: string; client: VideoApiClient; preview?: VideoOutput; error?: boolean }>();
  const [selectedPreview, setSelectedPreview] = useState<string>();
  useEffect(() => {
    setSelectedPreview(undefined);
  }, [outputKey, videoApiClient]);
  const outputSucceeded = isSuccessfulCreationOutput(output);
  const outputMedia = output?.media;
  const runId = output?.runId; const outputVersionId = output?.outputVersionId; const assetId = output?.assetId; const checksum = output?.checksum; const assetRoute = output?.assetRoute;
  useEffect(() => {
    let active = true;
    setLookup(undefined);
    if (media !== "video" || outputMedia !== "video" || !outputSucceeded || !videoApiClient?.getRelatedPreview || !runId || !outputVersionId || !assetId || !checksum
        || assetRoute !== `/api/v1/assets/${assetId}/content`) return () => { active = false; };
    void videoApiClient.getRelatedPreview({ runId, outputVersionId, assetId, checksum }).then((preview) => {
      if (active) setLookup({ key: outputKey, client: videoApiClient, preview });
    }).catch(() => { if (active) setLookup({ key: outputKey, client: videoApiClient, error: true }); });
    return () => { active = false; };
  }, [media, outputMedia, outputSucceeded, runId, outputVersionId, assetId, checksum, assetRoute, outputKey, videoApiClient]);
  const candidate = lookup?.key === outputKey && lookup.client === videoApiClient ? lookup.preview : undefined;
  const related = output?.runId && candidate?.runId === output.runId && candidate.immutable === true
    && /^ast_[A-Za-z0-9_-]+$/.test(candidate.assetId ?? "") && /^outv_[A-Za-z0-9_-]+$/.test(candidate.outputVersionId ?? "")
    && candidate.assetId !== output.assetId && candidate.outputVersionId !== output.outputVersionId && candidate.checksum !== output.checksum
    && /^[a-f0-9]{64}$/.test(candidate.checksum ?? "") && /^[a-f0-9]{64}$/.test(output.checksum ?? "")
    && /^man_[A-Za-z0-9_-]+$/.test(candidate.manifestId ?? "") && candidate.mimeType?.startsWith("video/")
    && candidate.assetRoute === `/api/v1/assets/${candidate.assetId}/content` ? candidate : undefined;
  const showRelated = Boolean(related && selectedPreview === outputKey);
  const displayedOutput: CreationArtifactOutput | undefined = showRelated && related && output ? {
    ...output, assetId: related.assetId, outputVersionId: related.outputVersionId, assetRoute: related.assetRoute,
    posterRoute: undefined, checksum: related.checksum, mimeType: related.mimeType, width: related.width, height: related.height,
    durationMs: related.durationMs, label: t("video.preview"),
  } : output;
  const latest = artifact?.latestOutput;
  const inProgress = latest && ["queued", "running"].includes(latest.status);
  const failed = latest && ["failed", "quarantined", "cancelled"].includes(latest.status);
  const item = displayedOutput ? creationOutputAsGalleryItem(displayedOutput, media) : undefined;
  const sourceUrl = output?.assetRoute;
  const width = Math.max(1, output?.width ?? 0);
  const height = Math.max(1, output?.height ?? 0);
  const canMask = Boolean(inpaintOpen && media === "image" && sourceUrl && output?.width && output?.height && !inpaintDisabled);
  const emptyTitle = media === "video" ? t("video.empty", "No video yet") : t("image.empty", "No image yet");
  const defaultEmptyCopy = t("media.emptyHelp", "Generate to place media here. Prompt and settings stay on this screen.");

  return (
    <section className="media-stage" aria-label="Generated media stage" data-asset-id={output?.assetId} data-output-version-id={output?.outputVersionId} data-zoom={zoom}>
      <div className="media-stage-canvas" style={zoom === "actual" ? { transform: `scale(${scale})`, transformOrigin: "center center" } : undefined}>
        {related && <div role="group" aria-label={t("video.outputChoice")}>
          <button type="button" className="secondary-button tiny" aria-pressed={!showRelated} onClick={() => setSelectedPreview(undefined)}>{t("video.final")}</button>
          <button type="button" className="secondary-button tiny" aria-pressed={showRelated} onClick={() => setSelectedPreview(outputKey)}>{t("video.preview")}</button>
        </div>}
        {lookup?.key === outputKey && lookup.client === videoApiClient && lookup.error && <p role="status">{t("video.previewUnavailable", "Preview is unavailable; the final video remains available.")}</p>}
        <div className="media-stage-entry" key={item ? `${displayedOutput?.outputVersionId ?? displayedOutput?.assetId ?? "output"}:${media}` : `empty:${media}`}>
            {item && media === "video" && displayedOutput?.assetRoute ? (
              <VideoFrameEditor
                key={`${displayedOutput.outputVersionId ?? ""}:${displayedOutput.assetId ?? ""}:${displayedOutput.assetRoute}`}
                output={displayedOutput}
                onEdit={showRelated ? undefined : onVideoFrameEdit}
                loadAssetMedia={loadAssetMedia}
              />
            ) : item ? (
              <StageImage output={output!} loadAssetMedia={loadAssetMedia} />
            ) : (
              <EmptyState
                title={emptyTitle}
                action={<InlineHelp label={emptyTitle}><strong>{emptyTitle}</strong><p>{defaultEmptyCopy}</p></InlineHelp>}
              >
                {emptyCopy}
              </EmptyState>
            )}
        </div>
        {canMask && (
          <div className="media-stage-inpaint">
            <ImageMaskEditor
              ref={maskEditorRef}
              sourceURL={sourceUrl}
              initialMaskURL={initialMaskURL}
              sourceWidth={width}
              sourceHeight={height}
              loadAssetMedia={loadAssetMedia}
              onChange={onMaskDirtyChange}
            />
          </div>
        )}
      </div>
      {inProgress && <p className="media-stage-status" role="status">Generation in progress. The last successful output stays on the stage.</p>}
      {failed && output && <p className="media-stage-status" role="status">The latest Run needs attention. The last successful output stays on the stage.</p>}
      {failed && !output && <p className="media-stage-status" role="status">The latest Run needs attention.</p>}
    </section>
  );
}

export default MediaStage;
