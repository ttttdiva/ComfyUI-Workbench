import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { MediaStage, stickySuccessfulOutput } from "./MediaStage";
import type { CreationArtifact } from "./api/creationArtifactsClient";

const success: CreationArtifact = {
  id: "pdr_stage",
  media: "image",
  label: "Stage",
  status: "succeeded",
  revisionId: "prv_stage",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  references: [],
  settings: {},
  outputIds: ["out"],
  outputCount: 1,
  latestOutput: {
    media: "image",
    status: "succeeded",
    createdAt: "2026-09-01T00:00:00Z",
    updatedAt: "2026-09-01T00:00:00Z",
    assetRoute: "/api/v1/assets/ast_ok/content",
    label: "Kept output",
    mimeType: "image/png",
    width: 512,
    height: 512,
  },
  createdAt: "2026-09-01T00:00:00Z",
  updatedAt: "2026-09-01T00:00:00Z",
};

describe("MediaStage", () => {
  it("keeps the last successful projection when latestOutput becomes queued", () => {
    const remembered = success.latestOutput;
    const queued: CreationArtifact = {
      ...success,
      status: "queued",
      latestOutput: { ...success.latestOutput!, status: "queued", label: "Queued run" },
    };
    expect(stickySuccessfulOutput(queued, remembered)?.label).toBe("Kept output");
    const { rerender } = render(<MediaStage media="image" artifact={success} />);
    rerender(<MediaStage media="image" artifact={queued} />);
    expect(screen.getByText(/Generation in progress/i)).toBeInTheDocument();
  });

  it("keeps the default empty-stage instruction behind the title help and preserves custom copy", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<MediaStage media="image" />);

    expect(screen.getByRole("heading", { name: "画像はまだありません" })).toBeInTheDocument();
    expect(screen.queryByText(/生成するとここに表示されます/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "画像はまだありませんの説明" }));
    expect(screen.getByRole("dialog", { name: "画像はまだありませんの説明" })).toHaveTextContent(/生成するとここに表示されます/);
    await user.keyboard("{Escape}");

    rerender(<MediaStage media="image" emptyCopy="Choose a ready asset to preview it." />);
    expect(screen.getByText("Choose a ready asset to preview it.")).toBeInTheDocument();
    expect(screen.queryByText(/生成するとここに表示されます/)).not.toBeInTheDocument();

    rerender(<MediaStage media="video" />);
    expect(screen.getByRole("heading", { name: "動画はまだありません" })).toBeInTheDocument();
    expect(screen.queryByText(/生成するとここに表示されます/)).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "動画はまだありませんの説明" }));
    expect(screen.getByRole("dialog", { name: "動画はまだありませんの説明" })).toHaveTextContent(/生成するとここに表示されます/);
  });
});
