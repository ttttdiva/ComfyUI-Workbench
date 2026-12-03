import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MaterialEditor } from "./MaterialEditor";
import type { VariationProgramApiClient } from "./api/variationProgramTypes";
import type { LibraryAsset } from "./api/coreTypes";

describe("MaterialEditor tag analysis", () => {
  it("requires CL consent, sends the threshold and applies checked tags with provenance", async () => {
    const user = userEvent.setup();
    const checksum = "a".repeat(64);
    const asset = { assetId: "ast_one", label: "Image", checksum, mediaType: "picture", state: "ready" } as LibraryAsset;
    const analyzeAssetTags = vi.fn(async () => ({ tags: [
      { tag: "blue_hair", confidence: 0.91, group: "general" },
      { tag: "alice", confidence: 0.7, group: "character" },
      { tag: "series", confidence: 0.6, group: "copyright" },
      { tag: "weak_series", confidence: 0.59, group: "copyright" },
      { tag: "rating", confidence: 0.99, group: "rating" },
    ] }));
    const createComponent = vi.fn(async () => ({}));
    render(<MaterialEditor assets={[asset]} initialAsset={asset} canvasApiClient={{ analyzeAssetTags }} apiClient={{ createComponent } as unknown as VariationProgramApiClient} onClose={() => {}} onSaved={() => {}} />);
    await user.click(screen.getByText("タグ抽出", { selector: "summary" }));
    const analyze = screen.getByRole("button", { name: "タグ抽出" });
    expect(analyze).toBeDisabled();
    await user.click(screen.getByRole("checkbox", { name: /CL Tagger license/ }));
    const threshold = screen.getByLabelText("候補選択の閾値");
    expect(threshold).toHaveValue(0.5);
    await user.click(analyze);
    expect(analyzeAssetTags).toHaveBeenCalledWith("ast_one", { checksum, threshold: 0.5, modelId: "cl-tagger-v2-v2_01a", licenseAcknowledged: true });
    const alice = await screen.findByRole("checkbox", { name: /alice/ });
    const blue = screen.getByRole("checkbox", { name: /blue_hair/ });
    expect(alice.compareDocumentPosition(blue) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(screen.getByRole("checkbox", { name: /series \(60%/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /weak_series/ })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: /rating:/ })).not.toBeChecked();
    await user.click(screen.getByRole("checkbox", { name: /series \(60%/ }));
    await user.click(blue);
    await user.click(screen.getByRole("button", { name: "選択したタグを追加" }));
    expect(screen.getByLabelText("タグ")).toHaveValue("alice");
    await user.type(screen.getByLabelText("名前"), "Alice");
    await user.type(screen.getByLabelText("handle"), "alice");
    await user.click(screen.getByRole("button", { name: "保存" }));
    expect(createComponent).toHaveBeenCalledWith(expect.objectContaining({ templateSource: "alice", provenance: { tagger: { model_id: "cl-tagger-v2-v2_01a", threshold: 0.5 } } }));
    expect(screen.getByRole("checkbox", { name: /CL Tagger license/ })).not.toBeChecked();
  });
});


describe("MaterialEditor タイトル候補", () => {
  it("provider に応じて同意を送り、エラーを表示する", async () => {
    const user = userEvent.setup();
    const suggestMaterialTitle = vi.fn().mockResolvedValueOnce([]).mockRejectedValueOnce(new Error("外部 provider の利用には同意が必要です"));
    const assistantEditingApiClient = { getCapabilities: async () => [
      { key: "local", label: "ローカル", enabled: true, providerId: "local", modelId: "model", requiresExternalEgress: false, supportsCostBudget: false },
      { key: "remote", label: "外部", enabled: true, providerId: "remote", modelId: "model", requiresExternalEgress: true, supportsCostBudget: true },
      { key: "off", label: "無効", enabled: false },
    ] } as unknown as import("./api/assistantEditingClient").AssistantEditingApiClient;
    render(<MaterialEditor category="character" assets={[]} assistantEditingApiClient={assistantEditingApiClient} apiClient={{ suggestMaterialTitle } as unknown as VariationProgramApiClient} onClose={() => {}} onSaved={() => {}} />);
    const select = await screen.findByLabelText("タイトル生成の provider / model");
    await screen.findByRole("option", { name: "ローカル" });
    expect(screen.queryByRole("option", { name: "無効" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("checkbox", { name: "タイトル生成を許可" }));
    await user.selectOptions(select, "local");
    expect(screen.queryByLabelText("外部 provider へのテキスト送信を許可")).not.toBeInTheDocument();
    expect(screen.queryByLabelText("タイトル生成の上限費用（micros）")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "タイトル候補" }));
    expect(suggestMaterialTitle).toHaveBeenCalledWith(expect.objectContaining({ providerId: "local", modelId: "model", externalEgress: false, maxCostMicros: undefined }));
    await user.selectOptions(select, "remote");
    expect(screen.getByRole("button", { name: "タイトル候補" })).toBeDisabled();
    await user.click(screen.getByLabelText("外部 provider へのテキスト送信を許可"));
    await user.click(screen.getByRole("button", { name: "タイトル候補" }));
    expect(suggestMaterialTitle).toHaveBeenLastCalledWith(expect.objectContaining({ providerId: "remote", modelId: "model", externalEgress: true, maxCostMicros: 0 }));
    expect(await screen.findByRole("alert")).toHaveTextContent("外部 provider の利用には同意が必要です");
  });
});
