import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import LibraryWorkspace from "./LibraryWorkspace";
import { createHttpIibApiClient } from "./api/iibClient";
import type { LibraryAsset } from "./api/coreTypes";
import { LocaleProvider, useLocale } from "./i18n";

const assets: LibraryAsset[] = [
  { assetId: "ast_synthetic_a", label: "Amber reference", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "a".repeat(64), contentUrl: "/synthetic/amber" },
  { assetId: "ast_synthetic_b", label: "Blue reference", mediaType: "picture", mimeType: "image/png", state: "ready", checksum: "b".repeat(64), contentUrl: "/synthetic/blue" },
];
const generated = [
  { id: "synthetic_a", title: "Amber output", mediaType: "picture" as const },
  { id: "synthetic_b", title: "Blue output", mediaType: "picture" as const },
];

function LanguageSwitch() {
  const { setLocale } = useLocale();
  return <button onClick={() => setLocale("en")}>English</button>;
}

describe("任意の画像・動画ブラウザと基本 Library", () => {
  it("Generated と Assets の基本操作では IIB HTTP を呼ばない", async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.fn<typeof fetch>(async () => { throw new Error("予期しない IIB HTTP 呼び出し"); });
    const onSelectAsset = vi.fn();
    render(<LibraryWorkspace generated={generated} assets={assets} onSelectAsset={onSelectAsset} onSetOutputsFavorite={vi.fn()} iibApiClient={createHttpIibApiClient({ fetchImpl: fetchSpy })} />);
    expect(screen.getByRole("tab", { name: "画像ブラウザ" })).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "Browser" })).not.toBeInTheDocument();
    expect(screen.getByText("Amber output")).toBeInTheDocument();
    expect(screen.getByText("Blue output")).toBeInTheDocument();
    await user.type(screen.getByRole("searchbox"), "Amber");
    expect(screen.getByText("Amber output")).toBeInTheDocument();
    expect(screen.queryByText("Blue output")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Preview Amber output" }));
    expect(screen.getByRole("dialog", { name: "Amber output" })).toBeInTheDocument();
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Select" }));
    await user.click(screen.getByRole("checkbox", { name: "Select Amber output" }));
    expect(screen.getByText("1 selected")).toBeInTheDocument();
    await user.clear(screen.getByRole("searchbox"));
    await user.click(screen.getByRole("tab", { name: /Assets/ }));
    expect(screen.getByRole("heading", { name: "Amber reference" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Blue reference" })).toBeInTheDocument();
    await user.type(screen.getByRole("searchbox"), "Blue");
    expect(screen.queryByRole("heading", { name: "Amber reference" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Open Blue reference" }));
    expect(onSelectAsset).toHaveBeenCalledWith(assets[1]);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("Browser を明示選択した時だけ合成 session 応答を要求する", async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ enabled: true, available: true, path: "/synthetic-iib" }), { status: 200, headers: { "Content-Type": "application/json" } }));
    render(<LibraryWorkspace generated={generated} iibApiClient={createHttpIibApiClient({ fetchImpl: fetchSpy })} />);
    expect(fetchSpy).not.toHaveBeenCalled();
    await user.click(screen.getByRole("tab", { name: "画像ブラウザ" }));
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(1));
    expect(fetchSpy).toHaveBeenCalledWith("/api/v1/integrations/iib/session", expect.objectContaining({ method: "POST" }));
    expect(await screen.findByTitle("画像・動画ブラウザ")).toHaveAttribute("src", "/synthetic-iib");
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it("英語では Browser を表示し、切替だけでは session を要求しない", async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.fn<typeof fetch>(async () => { throw new Error("予期しない IIB HTTP 呼び出し"); });
    render(<LocaleProvider><LanguageSwitch /><LibraryWorkspace iibApiClient={createHttpIibApiClient({ fetchImpl: fetchSpy })} /></LocaleProvider>);
    expect(screen.getByRole("tab", { name: "画像ブラウザ" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "English" }));
    expect(screen.getByRole("tab", { name: "Browser" })).toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: "画像ブラウザ" })).not.toBeInTheDocument();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
