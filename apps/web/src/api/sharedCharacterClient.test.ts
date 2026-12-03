import { describe, expect, it, vi } from "vitest";
import { createHttpSharedCharacterClient } from "./sharedCharacterClient";
import { isCharacterComponent } from "../characterComponent";

describe("共有キャラクター client", () => {
  it("API のエラー本文を表示する", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { message: "41に接続できません" } }), { status: 503, headers: { "Content-Type": "application/json" } }));
    await expect(createHttpSharedCharacterClient({ fetchImpl }).status()).rejects.toThrow("41に接続できません");
  });
  it("素材と組み込みのキャラ部品を区別せず判定する", () => {
    expect(isCharacterComponent({ materialCategory: "character" })).toBe(true);
    expect(isCharacterComponent({ roleId: "character" })).toBe(true);
    expect(isCharacterComponent({ roleId: "pose" })).toBe(false);
  });
});
