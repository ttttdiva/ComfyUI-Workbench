import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import LibraryWorkspace from "./LibraryWorkspace";
import type { LibraryAsset } from "./api/coreTypes";
import type { ImageTransformApiClient } from "./api/imageTransformTypes";

const image = (assetId: string, label: string, mimeType: string): LibraryAsset => ({
  assetId,
  label,
  mediaType: "picture",
  mimeType,
  state: "ready",
  checksum: "a".repeat(64),
  contentUrl: "/api/v1/assets/" + assetId + "/content",
});
const video: LibraryAsset = {
  assetId: "ast_video_source",
  label: "clip.mp4",
  mediaType: "video",
  mimeType: "video/mp4",
  state: "ready",
  checksum: "b".repeat(64),
  contentUrl: "/api/v1/assets/ast_video_source/content",
};

describe("Library image transform selection", () => {
  it("Select all picks only supported image assets and opens one shared batch dialog", () => {
    const apiClient: ImageTransformApiClient = {
      capability: vi.fn(),
      preview: vi.fn(),
      submit: vi.fn(),
    };
    render(
      <LibraryWorkspace
        activeSection="assets"
        assets={[
          image("ast_png_source", "first.png", "image/png"),
          image("ast_webp_source", "second.webp", "image/webp"),
          video,
        ]}
        imageTransformApiClient={apiClient}
        transformJobClient={{ getJob: vi.fn() }}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Select all images" }));
    expect(screen.getByRole("checkbox", { name: "Select first.png for transform" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Select second.webp for transform" })).toBeChecked();
    expect(screen.queryByRole("checkbox", { name: /clip\.mp4.*transform/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Transform selected" }));
    expect(screen.getByRole("heading", { name: "2枚を一括変換" })).toBeInTheDocument();
  });

  it("offers a single-image Transform action without forcing multi-select", () => {
    render(
      <LibraryWorkspace
        activeSection="assets"
        assets={[image("ast_png_source", "first.png", "image/png")]}
        imageTransformApiClient={{ capability: vi.fn(), preview: vi.fn(), submit: vi.fn() }}
        transformJobClient={{ getJob: vi.fn() }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Transform" }));
    expect(screen.getByRole("heading", { name: "画像を変換" })).toBeInTheDocument();
  });
});
