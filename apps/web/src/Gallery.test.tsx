import { render, fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi, afterEach } from "vitest";
import { AssetMediaPreview, buildGalleryDownloadFilename, clearGalleryViewedState, downloadGalleryMedia, GalleryMediaCard, GALLERY_VIEWED_STORAGE_KEY, imageHistoryDetail, VirtualizedGalleryGrid, type GalleryMediaItem } from "./Gallery";

function item(index: number): GalleryMediaItem {
  return {
    id: `gal_${index}`,
    title: `Asset ${index}`,
    mediaType: index % 10 === 0 ? "video" : "picture",
    thumbnailUrl: `/api/v1/assets/ast_gallery_${index}/thumbnail`,
    posterUrl: `/api/v1/assets/ast_gallery_${index}/poster`,
    contentUrl: `/api/v1/assets/ast_gallery_${index}/content`,
  };
}

afterEach(() => {
  clearGalleryViewedState();
});

describe("Gallery media and virtualization", () => {
  it("projects FLUX3 prompt receipt fields into History detail without losing source prompt", () => {
    const detail = imageHistoryDetail({
      workflowKey: "builtin_flux3_klein",
      workflowVersionId: "wfv_flux3_gallery_12345678",
      originalPrompt: "short source",
      expandedPrompt: "worker expanded caption",
      promptUpsamplingEnabled: true,
      promptUpsamplerModel: "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
      settings: { steps: 16, cfg: 1, seed: 7, width: 2048, height: 1152, face_refine_enabled: false, hand_refine_enabled: true },
    });
    expect(detail).toContain("Prompt short source");
    expect(detail).toContain("Expanded prompt worker expanded caption");
    expect(detail).toContain("Prompt upsampling ON");
    expect(detail).toContain("Upsampler qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors");
    expect(detail).toContain("Face refine OFF");
    expect(detail).toContain("Hand refine ON");
    expect(detail).toContain("Workflow wfv_flux3_gallery_12345678");
  });

  it("shows large decimal seed strings exactly in History detail", () => {
    expect(imageHistoryDetail({ settings: { seed: "9223372036854775807" } })).toBe("Seed 9223372036854775807");
    expect(imageHistoryDetail({ settings: { seed: "0" } })).toBe("Seed 0");
    expect(imageHistoryDetail({ settings: { seed: "12e4" } })).toBeUndefined();
  });

  it("mounts a bounded window for 1,000 assets and does not preload full video", () => {
    const assets = Array.from({ length: 1000 }, (_, index) => item(index));
    const { container } = render(<VirtualizedGalleryGrid items={assets} renderItem={(asset) => <GalleryMediaCard key={asset.id} item={asset} /> } />);
    expect(container.querySelectorAll("[data-gallery-card]").length).toBeLessThanOrEqual(120);
    expect(container.querySelectorAll("*").length).toBeLessThanOrEqual(120);
    expect(container.querySelectorAll("img").length).toBeLessThanOrEqual(120);
    expect(container.querySelectorAll("video").length).toBeLessThanOrEqual(120);
    expect(Array.from(container.querySelectorAll("video")).every((video) => video.getAttribute("preload") === "none")).toBe(true);
    expect(container.querySelector("img[src$='/thumbnail']")).toBeInTheDocument();
    expect(container.querySelector("video[src$='/content']")).toBeInTheDocument();
  });

  it("windows by the rendered column count and row height instead of the declared 3x340 geometry", () => {
    // Phone layout: responsive CSS collapses the grid to one column and each
    // card (with evaluation/transform controls) is 800px tall.  Using the
    // declared geometry maps a scroll to the wrong slice and leaves a blank
    // viewport.
    const realStyle = window.getComputedStyle.bind(window);
    const styleSpy = vi.spyOn(window, "getComputedStyle").mockImplementation((element: Element) => {
      const style = realStyle(element);
      if (!element.classList.contains("gallery-virtual-grid")) return style;
      return { ...style, gridTemplateColumns: "343px", rowGap: "14px" } as CSSStyleDeclaration;
    });
    const rectSpy = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      const height = this.classList.contains("gallery-virtual-grid") ? this.children.length * 814 - 14 : 0;
      return { x: 0, y: 0, top: 0, left: 0, right: 343, bottom: height, width: 343, height, toJSON: () => ({}) } as DOMRect;
    });
    try {
      const assets = Array.from({ length: 40 }, (_, index) => item(index));
      const { container } = render(<VirtualizedGalleryGrid items={assets} renderItem={(asset) => <GalleryMediaCard key={asset.id} item={asset} />} />);
      const host = container.querySelector(".gallery-virtual-host") as HTMLDivElement;
      // 620px viewport / 814px rows -> 1 visible row + 2 overscan rows of 1 card.
      expect(host.dataset.renderedCount).toBe("3");
      fireEvent.scroll(host, { target: { scrollTop: 814 * 10 } });
      const titles = Array.from(container.querySelectorAll("[data-gallery-card] h3")).map((node) => node.textContent);
      expect(titles).toEqual(["Asset 9", "Asset 10", "Asset 11"]);
    } finally {
      styleSpy.mockRestore();
      rectSpy.mockRestore();
    }
  });

  it("uses the canonical poster/content routes for video without eager loader calls", () => {
    const loader = vi.fn();
    render(<AssetMediaPreview item={item(0)} onOpen={() => loader()} />);
    const video = screen.getByLabelText("Generated video");
    expect(video).toHaveAttribute("poster", "/api/v1/assets/ast_gallery_0/poster");
    expect(video).toHaveAttribute("src", "/api/v1/assets/ast_gallery_0/content");
    expect(video).toHaveAttribute("preload", "none");
    expect(loader).not.toHaveBeenCalled();
    fireEvent.doubleClick(video.parentElement!);
    expect(loader).toHaveBeenCalledTimes(1);
  });

  it("does not render external media routes", () => {
    const { container } = render(<AssetMediaPreview item={{ ...item(1), thumbnailUrl: "https://foreign.invalid/full.png", contentUrl: "https://foreign.invalid/full.png" }} />);
    expect(container.querySelector("img")).not.toBeInTheDocument();
    expect(container.querySelector(".gallery-media-fallback")).toHaveTextContent("Saved output");
  });

  it("loads protected media through a blob URL and revokes it on unmount", async () => {
    const createObjectURL = vi.fn(() => "blob:gallery-protected");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async () => new Blob(["asset"], { type: "image/png" }));
    const { unmount } = render(<AssetMediaPreview item={item(1)} loadAssetMedia={loader} />);
    await waitFor(() => expect(screen.getByRole("img")).toHaveAttribute("src", "blob:gallery-protected"));
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_gallery_1/thumbnail");
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:gallery-protected");
    vi.unstubAllGlobals();
  });

  it("shows protected loading and error fallbacks before recovering media on retry", async () => {
    const createObjectURL = vi.fn(() => "blob:gallery-recovered");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    let rejectFirst!: (reason?: unknown) => void;
    const loader = vi.fn<(route: string) => Promise<Blob>>();
    loader.mockImplementationOnce(() => new Promise<Blob>((_resolve, reject) => { rejectFirst = reject; }));
    loader.mockResolvedValueOnce(new Blob(["asset"], { type: "image/png" }));
    const { unmount } = render(<AssetMediaPreview item={item(1)} loadAssetMedia={loader} />);

    expect(await screen.findByRole("img", { name: "Loading protected media…" })).toBeInTheDocument();
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_gallery_1/thumbnail");

    rejectFirst(new Error("expired"));
    expect(await screen.findByRole("button", { name: "Retry media" })).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Saved output" })).toHaveTextContent("Saved output");

    fireEvent.click(screen.getByRole("button", { name: "Retry media" }));
    await waitFor(() => expect(loader).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.getByRole("img", { name: "Asset 1" })).toHaveAttribute("src", "blob:gallery-recovered"));
    expect(screen.queryByRole("button", { name: "Retry media" })).not.toBeInTheDocument();
    unmount();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:gallery-recovered");
    vi.unstubAllGlobals();
  });

  it("offers a retry when protected media fetch fails", async () => {
    const loader = vi.fn().mockRejectedValueOnce(new Error("expired")).mockResolvedValueOnce(new Blob(["asset"], { type: "image/png" }));
    const { container } = render(<AssetMediaPreview item={item(1)} loadAssetMedia={loader} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Retry media" })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Retry media" }));
    await waitFor(() => expect(loader).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(container.querySelector(".gallery-media-fallback")).toBeNull());
  });

  it("builds a safe filename from timestamp, seed, and media type only", () => {
    const value = buildGalleryDownloadFilename({
      id: "ast_secret_scope_id",
      title: "../../prompt with credentials",
      label: "Output / private",
      mediaType: "video",
      mimeType: "video/mp4",
      seed: "42;../../token",
      createdAt: "2026-08-28T01:02:03.000Z",
    }, new Date("2020-01-01T00:00:00.000Z"));
    expect(value).toBe("20260828010203-42.mp4");
    expect(value).not.toContain("secret");
    expect(value).not.toContain("prompt");
    expect(value).not.toContain("credentials");
  });

  it("downloads protected content through a blob URL and revokes it", async () => {
    const createObjectURL = vi.fn(() => "blob:gallery-download");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async () => new Blob(["asset"], { type: "image/png" }));
    const clicked: HTMLAnchorElement[] = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { clicked.push(this); });
    const downloaded = await downloadGalleryMedia({ ...item(8), seed: 808, createdAt: "2026-08-28T01:02:03.000Z" }, loader);
    expect(downloaded).toBe(true);
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_gallery_8/content");
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(click).toHaveBeenCalledTimes(1);
    expect(clicked[0]).toHaveAttribute("href", "blob:gallery-download");
    expect(clicked[0]).toHaveAttribute("download", "20260828010203-808.png");
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith("blob:gallery-download"));
    click.mockRestore();
    vi.unstubAllGlobals();
  });

  it("uses the protected JPEG bytes when gallery MIME metadata is absent", async () => {
    const createObjectURL = vi.fn(() => "blob:gallery-jpeg-fallback");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async () => new Blob(["jpeg"], { type: "image/jpeg" }));
    const clicked: HTMLAnchorElement[] = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { clicked.push(this); });
    const downloaded = await downloadGalleryMedia({ ...item(81), seed: 81, createdAt: "2026-08-28T01:02:03.000Z" }, loader);
    expect(downloaded).toBe(true);
    expect(clicked[0]).toHaveAttribute("download", "20260828010203-81.jpg");
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith("blob:gallery-jpeg-fallback"));
    click.mockRestore();
    vi.unstubAllGlobals();
  });

  it("keeps the declared JPEG MIME extension when gallery metadata includes it", async () => {
    const createObjectURL = vi.fn(() => "blob:gallery-jpeg-declared");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL }));
    const loader = vi.fn(async () => new Blob(["jpeg"], { type: "image/jpeg" }));
    const clicked: HTMLAnchorElement[] = [];
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function (this: HTMLAnchorElement) { clicked.push(this); });
    const downloaded = await downloadGalleryMedia({ ...item(82), mimeType: "image/jpeg", seed: 82, createdAt: "2026-08-28T01:02:03.000Z" }, loader);
    expect(downloaded).toBe(true);
    expect(clicked[0]).toHaveAttribute("download", "20260828010203-82.jpg");
    await waitFor(() => expect(revokeObjectURL).toHaveBeenCalledWith("blob:gallery-jpeg-declared"));
    click.mockRestore();
    vi.unstubAllGlobals();
  });

  it("marks an opened output as viewed with visible and ARIA state", () => {
    const onOpen = vi.fn();
    const parentClick = vi.fn();
    const { container } = render(<div onClick={parentClick}><GalleryMediaCard item={item(9)} onOpen={onOpen} /></div>);
    const card = container.querySelector("[data-gallery-card='gal_9']")!;
    expect(card).toHaveAttribute("data-gallery-viewed", "false");
    fireEvent.click(screen.getByRole("button", { name: "Open full preview" }));
    expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ id: "gal_9" }));
    expect(parentClick).not.toHaveBeenCalled();
    expect(card).toHaveAttribute("data-gallery-viewed", "true");
    expect(screen.getByRole("group", { name: "Viewed output" })).toHaveAttribute("data-gallery-viewed", "true");
    expect(window.sessionStorage.getItem(GALLERY_VIEWED_STORAGE_KEY)).toContain("gal_9");
  });
});
