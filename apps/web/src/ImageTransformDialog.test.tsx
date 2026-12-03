import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ImageTransformDialog } from "./ImageTransformDialog";
import type { ImageTransformApiClient } from "./api/imageTransformTypes";

describe("ImageTransformDialog", () => {
  it("submits one Run per image and keeps partial failures visible", async () => {
    const submit = vi.fn(async (assetId: string) => ({
      runId: assetId === "ast_png_source" ? "run_success01" : "run_failure01",
      status: assetId === "ast_png_source" ? "succeeded" as const : "failed" as const,
      requestDigest: "a".repeat(64),
      sourceAssetId: assetId,
      specDigest: "b".repeat(64),
    }));
    const apiClient: ImageTransformApiClient = {
      capability: vi.fn(),
      preview: vi.fn(),
      submit,
    };
    const getJob = vi.fn();
    const completed = vi.fn();

    render(
      <ImageTransformDialog
        sources={[
          { assetId: "ast_png_source", label: "one.png", mimeType: "image/png", width: 100, height: 100 },
          { assetId: "ast_jpeg_source", label: "two.jpg", mimeType: "image/jpeg", width: 200, height: 120 },
        ]}
        apiClient={apiClient}
        jobClient={{ getJob }}
        onClose={vi.fn()}
        onCompleted={completed}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "2件を変換" }));

    await waitFor(() => expect(submit).toHaveBeenCalledTimes(2));
    expect(submit.mock.calls[0]?.[0]).toBe("ast_png_source");
    expect(submit.mock.calls[1]?.[0]).toBe("ast_jpeg_source");
    expect(getJob).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.getByText("1 完了 / 1 失敗 / 2 件")).toBeInTheDocument());
    expect(screen.getByText("完了")).toBeInTheDocument();
    expect(screen.getByText("失敗")).toBeInTheDocument();
    await waitFor(() => expect(completed).toHaveBeenCalledTimes(1));
  });

  it("keeps WebP lossless disabled for mixed Same-format batches", () => {
    render(
      <ImageTransformDialog
        sources={[
          { assetId: "ast_webp_source", label: "one.webp", mimeType: "image/webp" },
          { assetId: "ast_png_source", label: "two.png", mimeType: "image/png" },
        ]}
        apiClient={{ capability: vi.fn(), preview: vi.fn(), submit: vi.fn() }}
        jobClient={{ getJob: vi.fn() }}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByRole("checkbox", { name: "WebP可逆圧縮" })).toBeDisabled();
  });
});
