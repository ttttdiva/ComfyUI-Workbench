import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";
import type { LibraryAsset } from "./api/coreTypes";
import { StudioIcon } from "./StudioIcon";

export function H3ReferenceThumbnail({ asset, load }: { asset?: LibraryAsset; load?: ProtectedMediaLoader }) {
  const media = useProtectedMedia(asset?.thumbnailUrl ?? (asset?.mediaType === "picture" ? asset.contentUrl : undefined), load);
  return <span className="h3-reference-thumbnail">{media.url ? <img src={media.url} alt="" /> : <StudioIcon name={asset?.mediaType === "video" ? "video" : "assets"} />}</span>;
}
