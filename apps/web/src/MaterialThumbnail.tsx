import { useState } from "react";
import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";

/** 素材候補の小さなサムネイル。thumbnail が無い Asset（アップロード画像など）は本体へ切り替える。 */
export function MaterialThumbnail({ route, fallbackRoute, loadAssetMedia }: { route?: string; fallbackRoute?: string; loadAssetMedia?: ProtectedMediaLoader }) {
  const primary = useProtectedMedia(route, loadAssetMedia);
  const fallback = useProtectedMedia(primary.error ? fallbackRoute : undefined, loadAssetMedia);
  const url = primary.url ?? fallback.url;
  const [failedUrl, setFailedUrl] = useState<string>();
  return (route || fallbackRoute) && loadAssetMedia && url && url !== failedUrl
    ? <img className="material-suggestion-thumbnail" src={url} alt="" width={32} height={32} onError={() => setFailedUrl(url)} />
    : <span className="material-suggestion-thumbnail material-suggestion-placeholder" aria-hidden="true" />;
}
