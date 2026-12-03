import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import App from "./App";
import { createSimulationAppProps } from "./test/createSimulationAppProps";

describe("App image catalog recovery wiring", () => {
  it("refreshes the real Composer catalog after Global ComfyUI retry", async () => {
    const user = userEvent.setup();
    const props = createSimulationAppProps({ creationArtifactsApiClient: undefined });
    const imageClient = props.imageGenerationApiClient!;
    const fullCatalog = await imageClient.getImageGenerationCatalog!();
    const getCatalog = vi.fn().mockResolvedValue(fullCatalog);
    imageClient.getImageGenerationCatalog = getCatalog;
    const apiClient = props.apiClient;
    const unavailable = { status: "unreachable" as const, retryable: true, reasonCode: "unreachable" as const, action: "retry" as const };
    const available = { status: "available" as const, retryable: true, reasonCode: "ready" as const, action: "retry" as const };
    vi.spyOn(apiClient, "capabilities")
      .mockResolvedValueOnce({ capabilities: [], refreshedAt: "2026-10-16T00:00:00Z", comfyui: unavailable })
      .mockResolvedValue({ capabilities: [], refreshedAt: "2026-10-16T00:00:01Z", comfyui: available });

    render(<App {...props} />);
    await waitFor(() => expect(getCatalog).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("combobox", { name: /^(画像モデル|Image Model)$/ })).toHaveTextContent(/NovelAI V5 Full/));
    // The initial Composer request is resolved before the retry click, so a
    // later call cannot be mistaken for an unresolved first render.
    await new Promise<void>((resolve) => window.setTimeout(resolve, 0));
    const settledInitialCalls = getCatalog.mock.calls.length;
    const banner = screen.getByRole("status", { name: "ComfyUI dependency status" });
    await user.click(within(banner).getByRole("button", { name: "再試行" }));
    await waitFor(() => expect(getCatalog.mock.calls.length).toBeGreaterThan(settledInitialCalls));
  });
});
