import type { LibraryAsset } from "./api/coreTypes";
import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";

/** 既存Assetを確認する表示。生成OutputやRunを作成しない。 */
export function ReferenceMediaPreview({ asset, loadAssetMedia }: { asset: LibraryAsset; loadAssetMedia?: ProtectedMediaLoader }) {
  const media = useProtectedMedia(asset.contentUrl, loadAssetMedia);
  return <section className="reference-media-preview" aria-label="Reference preview">
    <div className="reference-preview-label">Reference preview <span>{asset.label}</span></div>
    {media.loading ? <p role="status">参照を読み込んでいます。</p> : media.error ? <p role="status">参照を取得できません。<button onClick={media.retry}>Retry</button></p> : media.url ? asset.mediaType === "video" ? <video src={media.url} controls playsInline preload="metadata" aria-label={asset.label} /> : asset.mediaType === "audio" ? <audio src={media.url} controls aria-label={asset.label} /> : <img src={media.url} alt={asset.label} /> : <p>参照のPreviewは利用できません。</p>}
  </section>;
}
