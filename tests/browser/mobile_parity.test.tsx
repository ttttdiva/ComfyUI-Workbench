import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "../../apps/web/src/App";
import { H3Workspace } from "../../apps/web/src/H3Workspace";
import { createFakeApiClient } from "../../apps/web/src/api/fakeClient";
import { createFakeCoreApiClient } from "../../apps/web/src/api/coreClient";
import { createFakeH3ApiClient } from "../../apps/web/src/api/h3Client";
import { createFakeLLMApiClient } from "../../apps/web/src/api/llmClient";
import type { CoreStudioApiClient } from "../../apps/web/src/api/coreTypes";
import type { H3ApiClient } from "../../apps/web/src/api/h3Types";
import type { LLMApiClient } from "../../apps/web/src/api/llmTypes";
import type { StudioApiClient } from "../../apps/web/src/api/types";

type SharedClients = {
  api: StudioApiClient;
  core: CoreStudioApiClient;
  llm: LLMApiClient;
  h3: H3ApiClient;
};

function setViewport(width: number, height = 900): void {
  Object.defineProperty(window, "innerWidth", { configurable: true, value: width });
  Object.defineProperty(window, "innerHeight", { configurable: true, value: height });
  window.dispatchEvent(new Event("resize"));
}

/** jsdom does not apply viewport media queries to getComputedStyle. Verify
 * the responsive contract from the injected stylesheet instead; a real
 * browser will apply these declarations at the viewport set above. */
function hasResponsiveDeclaration(selector: string, condition: string, property: string, expected: string): boolean {
  return Array.from(document.styleSheets).some((sheet) => {
    try {
      return Array.from(sheet.cssRules).some((rule) => {
        if (rule.type !== 4) return false;
        const mediaRule = rule as CSSMediaRule;
        if (mediaRule.conditionText !== condition) return false;
        return Array.from(mediaRule.cssRules).some((nested) => {
          if (nested.type !== 1) return false;
          const styleRule = nested as CSSStyleRule;
          return styleRule.selectorText === selector && styleRule.style.getPropertyValue(property).trim() === expected;
        });
      });
    } catch {
      return false;
    }
  });
}

function renderApp(clients: SharedClients, width: number) {
  setViewport(width);
  return render(
    <App
      apiClient={clients.api}
      coreApiClient={clients.core}
      llmApiClient={clients.llm}
      h3ApiClient={clients.h3}
    />,
  );
}

async function seedSharedBackend(): Promise<SharedClients & {
  runIds: string[];
  assetId: string;
}> {
  const clients: SharedClients = {
    api: createFakeApiClient(),
    core: createFakeCoreApiClient(),
    llm: createFakeLLMApiClient(),
    h3: createFakeH3ApiClient(),
  };

  const assetId = await clients.core.uploadAsset(
    new File(["deterministic-reference"], "reference.png", { type: "image/png" }),
  );
  const pack = await clients.core.createIdentityPack({
    name: "Parity identity",
    assets: [{ label: "front", role: "front", weight: 1, approved: true, traits: ["stable"], assetId }],
  });
  await clients.core.publishIdentityPack(pack.id);

  const pattern = await clients.core.createPattern({
    name: "Parity pattern",
    pose: "standing",
    composition: "centered",
    camera: "eye level",
    framing: "waist-up",
    crop: "leave headroom",
    gaze: "toward camera",
    background: "quiet studio",
    take: ["soft light"],
    doNotTake: ["hard shadows"],
  });
  const patternVersionId = pattern.patternVersionId ?? pattern.id;
  const batch = await clients.core.createBatch({
    composePlanId: "cmp_parity_0001",
    identityVersionId: `${pack.id}-version-2`,
    patternVersionIds: [patternVersionId],
    seeds: [101, 202],
    profile: "rpf_fake_verified",
    patternNames: { [patternVersionId]: pattern.name },
  });

  return { ...clients, runIds: batch.jobs.map((job) => job.id), assetId };
}

describe("responsive browser parity harness", () => {
  beforeEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    setViewport(1440);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("keeps Run and Asset history in one backend across desktop/mobile reload", async () => {
    const shared = await seedSharedBackend();
    const listJobsPage = vi.spyOn(shared.core, "listJobsPage");
    const listIdentityPacks = vi.spyOn(shared.core, "listIdentityPacks");

    const desktop = renderApp(shared, 1440);
    await waitFor(() => expect(listJobsPage).toHaveBeenCalled());
    expect(await screen.findAllByText(/Parity pattern preview/)).not.toHaveLength(0);

    const desktopRuns = (await shared.core.listJobsPage()).items.map((job) => job.id);
    const desktopAssets = (await shared.core.listIdentityPacks?.())?.flatMap((pack) => pack.assets.map((asset) => asset.assetId)) ?? [];
    expect(desktopRuns).toEqual(shared.runIds);
    expect(desktopAssets).toContain(shared.assetId);

    // A browser reload is represented by unmounting and remounting the view;
    // the clients (and therefore the server-owned state) are intentionally the
    // same objects.  No UI-local cache is used to make the assertion pass.
    desktop.unmount();
    const mobile = renderApp(shared, 390);
    await waitFor(() => expect(listJobsPage.mock.calls.length).toBeGreaterThanOrEqual(2));
    expect(await screen.findAllByText(/Parity pattern preview/)).not.toHaveLength(0);

    const mobileRuns = (await shared.core.listJobsPage()).items.map((job) => job.id);
    const mobileAssets = (await shared.core.listIdentityPacks?.())?.flatMap((pack) => pack.assets.map((asset) => asset.assetId)) ?? [];
    expect(mobileRuns).toEqual(desktopRuns);
    expect(mobileAssets).toEqual(desktopAssets);
    expect(listIdentityPacks.mock.calls.length).toBeGreaterThanOrEqual(2);
    expect(Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index)).sort()).toEqual(["generation-studio:theme"]);
    expect(window.localStorage.getItem("generation-studio:theme")).toMatch(/^(dark|light)$/);
    expect(window.sessionStorage.length).toBe(0);

    // The mobile queue is a sheet over the same hydrated Run collection.
    const nav = document.querySelector("nav.app-mobile-bottom-nav");
    expect(nav).not.toBeNull();
    fireEvent.click(nav!.querySelector("button:nth-child(3)") as HTMLElement);
    expect(await screen.findByRole("heading", { name: "Generation progress" })).toBeInTheDocument();
    mobile.unmount();
  });

  it("exposes one accessible mobile bottom nav and progressive sheet/drawer controls", async () => {
    const shared = await seedSharedBackend();
    const { container, unmount } = renderApp(shared, 390);
    const user = userEvent.setup();
    const nav = container.querySelector("nav.app-mobile-bottom-nav");
    expect(nav).not.toBeNull();
    expect(container.querySelector("nav.top-nav")).not.toBeNull();
    expect(container.querySelector("aside.queue-column")).not.toBeNull();
    expect(hasResponsiveDeclaration(".top-nav", "(max-width: 900px)", "display", "none")).toBe(true);
    expect(hasResponsiveDeclaration(".queue-column", "(max-width: 900px)", "display", "none")).toBe(true);
    expect(hasResponsiveDeclaration(".app-mobile-bottom-nav", "(max-width: 900px)", "display", "grid")).toBe(true);
    expect(hasResponsiveDeclaration(".app-mobile-bottom-nav", "(max-width: 900px)", "position", "fixed")).toBe(true);
    expect(hasResponsiveDeclaration("body:has(.h3-shell) .app-mobile-bottom-nav", "(max-width: 900px)", "display", "none")).toBe(false);
    expect(hasResponsiveDeclaration(".studio-shell", "(max-width: 900px)", "padding-bottom", "calc(var(--app-mobile-bottom-nav-height) + 10px)")).toBe(true);
    expect(hasResponsiveDeclaration(".h3-mobile-action-bar", "(max-width: 680px)", "bottom", "var(--app-mobile-bottom-nav-height)")).toBe(true);
    expect(hasResponsiveDeclaration(".h3-composer", "(max-width: 680px)", "padding-bottom", "calc(64px + var(--app-mobile-bottom-nav-height))")).toBe(true);
    expect(container.querySelectorAll(".app-mobile-bottom-nav")).toHaveLength(1);
    expect(container.querySelectorAll(".mobile-bottom-nav")).toHaveLength(0);
    expect(Array.from(nav.querySelectorAll("button")).map((button) => button.getAttribute("aria-label"))).toEqual(["Create", "Library", "Queue", "History", "More"]);
    expect(nav.querySelector("button:nth-child(4)")).toHaveTextContent("履歴");

    fireEvent.click(nav!.querySelector("button:nth-child(3)") as HTMLElement);
    const queueHeading = await screen.findByRole("heading", { name: "Generation progress" });
    expect(queueHeading).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Close queue sheet" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close queue sheet" }));

    // Navigating through the primary Library action must dismiss a stale
    // queue sheet and land on the canonical Generated tab.
    fireEvent.click(nav!.querySelector("button:nth-child(3)") as HTMLElement);
    expect(await screen.findByRole("dialog", { name: "Queue" })).toBeInTheDocument();
    await user.click(nav!.querySelector("button:nth-child(2)") as HTMLElement);
    expect(screen.queryByRole("dialog", { name: "Queue" })).not.toBeInTheDocument();
    expect(await screen.findByRole("tab", { name: /Generated/i })).toHaveAttribute("aria-selected", "true");
    expect(await screen.findByRole("heading", { name: "生成結果" })).toBeInTheDocument();

    fireEvent.click(nav!.querySelector("button:nth-child(4)") as HTMLElement);
    const history = await screen.findByRole("dialog", { name: "Queue and History" });
    expect(history).toBeInTheDocument();
    fireEvent.click(document.querySelector(".app-sheet-backdrop") as HTMLElement);

    fireEvent.click(nav!.querySelector("button:nth-child(5)") as HTMLElement);
    expect(await screen.findByRole("heading", { name: "Advanced" })).toBeInTheDocument();
    expect(screen.getByRole("tablist", { name: "Advanced surfaces" })).toBeInTheDocument();
    unmount();
  });

  it("keeps a pending H3 plan read-only until the shared backend reports a plan", async () => {
    const api = createFakeH3ApiClient();
    const queuedJob = {
      id: "h3j_parity_pending",
      workspaceId: "wsp_parity",
      projectId: "prj_parity",
      kind: "base" as const,
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      status: "queued" as const,
      label: "H3 Base plan",
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
    };
    vi.spyOn(api, "createJob").mockResolvedValue(queuedJob);
    vi.spyOn(api, "getJob").mockResolvedValue(queuedJob);
    const user = userEvent.setup();
    const { unmount } = render(
      <H3Workspace
        apiClient={api}
        capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }}
        prompt="A pending H3 request"
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        allowSimulation
      />,
    );
    await waitFor(() => expect(screen.getByRole("button", { name: /Plan H3/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    expect(await screen.findByText(/H3 plan queued/i)).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "H3 exact raw preview" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Apply immutable revision" })).not.toBeInTheDocument();
    expect(screen.getByText(/no Run created/i)).toBeInTheDocument();
    unmount();
  });
});
