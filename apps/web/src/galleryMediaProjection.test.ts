import { describe, expect, it } from "vitest";
import { resolveGalleryMedia } from "./galleryMediaProjection";
import type { CoreGalleryItem, LibraryAsset } from "./api/coreTypes";
import type { VideoJob } from "./api/videoTypes";
const item: CoreGalleryItem = { id: "gal_video", assetId: "ast_video", checksum: "a".repeat(64), mediaType: "picture", favorite: false, stage: "final", createdAt: "" };
const asset: LibraryAsset = { assetId: "ast_video", checksum: "a".repeat(64), mediaType: "video", mimeType: "video/mp4", state: "ready", width: 1344, height: 768, label: "Movie", contentUrl: "/api/v1/assets/ast_video/content" };
const job: VideoJob = { id: "vjob_video", status: "succeeded", progress: 100, label: "Video", createdAt: "", updatedAt: "", output: { assetId: "ast_video", checksum: "a".repeat(64), assetRoute: asset.contentUrl, posterRoute: "/api/v1/assets/ast_poster/content", label: "Video" } };
describe("Gallery media projection", () => {
  it("uses matching Asset metadata for a video incorrectly defaulted to picture", () => {
    const [result] = resolveGalleryMedia([item], [asset], [job]);
    expect(result).toMatchObject({ mediaType: "video", mimeType: "video/mp4", width: 1344, height: 768, posterUrl: job.output!.posterRoute });
    expect(item.mediaType).toBe("picture");
  });
  it("does not merge a mismatched checksum or a different asset", () => {
    expect(resolveGalleryMedia([item], [{ ...asset, checksum: "b".repeat(64) }], [{ ...job, output: { ...job.output!, assetId: "ast_other" } }])[0]).toBe(item);
  });
  it("keeps the typed Video receipt over a duplicate Core Run without a checksum", () => {
    const duplicate = { ...job, id: "run_video", output: { ...job.output!, checksum: undefined, posterRoute: undefined } };
    expect(resolveGalleryMedia([item], [], [job, duplicate])[0]).toMatchObject({ mediaType: "video", posterUrl: job.output!.posterRoute });
  });
});
