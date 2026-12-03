import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { GeneratedGallery, groupGenerated } from "./GeneratedGallery";
it("日時で並べ替え、日時未登録の成果物に架空の日付を付けない", () => {
  const groups = groupGenerated([{ id: "old", title: "old", createdAt: "2026-09-20T12:00:00Z" }, { id: "none", title: "none" }, { id: "new", title: "new", createdAt: "2026-09-29T12:00:00Z" }]);
  expect(groups.map(([, group]) => group.items[0].id)).toEqual(["new", "old", "none"]);
  expect(groups[2][1].label).toBe("日時未登録");
});
it("画像の選択と詳細表示を分離し、一覧では動画本体を取得しない", () => {
  const select = vi.fn(); const load = vi.fn(() => new Promise<Blob>(() => {}));
  render(<GeneratedGallery items={[{ id: "video", title: "Take", mediaType: "video", contentUrl: "/api/v1/assets/ast_video/content" }]} onSelect={select} loadAssetMedia={load} />);
  expect(load).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole("button", { name: "Preview Take" }));
  expect(select).toHaveBeenCalledTimes(1);
  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Details: Take" }));
  expect(screen.getByRole("dialog", { name: "Take" })).toBeInTheDocument();
  expect(load).toHaveBeenCalledWith("/api/v1/assets/ast_video/content");
});
