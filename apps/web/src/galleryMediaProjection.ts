import type { CoreGalleryItem, LibraryAsset } from "./api/coreTypes";
import type { VideoJob, VideoOutput } from "./api/videoTypes";

/** Galleryの省略されたmedia情報を、同じAssetの検証済みprojectionで補う。 */
export function resolveGalleryMedia(items: CoreGalleryItem[], assets: LibraryAsset[], jobs: VideoJob[]): CoreGalleryItem[] {
  const byAsset = new Map(assets.map(asset => [asset.assetId, asset]));
  const outputs = new Map<string, VideoOutput>();
  for (const job of jobs) {
    if (job.status !== "succeeded" || !job.output?.assetId) continue;
    const previous = outputs.get(job.output.assetId);
    if (!previous || (!previous.checksum && job.output.checksum)) outputs.set(job.output.assetId, job.output);
  }
  return items.map(item => {
    if (!item.assetId) return item;
    const asset = byAsset.get(item.assetId);
    const output = outputs.get(item.assetId);
    const assetMatches = asset && (!item.checksum || item.checksum === asset.checksum);
    const outputMatches = output && (!item.checksum || item.checksum === output.checksum);
    if (!assetMatches && !outputMatches) return item;
    return { ...item,
      mediaType: assetMatches ? asset.mediaType : "video",
      mimeType: (assetMatches ? asset.mimeType : undefined) ?? (outputMatches ? output.mimeType : undefined) ?? item.mimeType,
      width: (assetMatches ? asset.width : undefined) ?? (outputMatches ? output.width : undefined) ?? item.width,
      height: (assetMatches ? asset.height : undefined) ?? (outputMatches ? output.height : undefined) ?? item.height,
      durationMs: (assetMatches ? asset.durationMs : undefined) ?? (outputMatches ? output.durationMs : undefined) ?? item.durationMs,
      posterUrl: item.posterUrl || (assetMatches ? asset.posterUrl : undefined) || (outputMatches ? output.posterRoute : undefined),
      thumbnailUrl: item.thumbnailUrl || (assetMatches ? asset.thumbnailUrl : undefined) || (outputMatches ? output.posterRoute : undefined),
    };
  });
}
