import { describe, expect, it, vi } from "vitest";
import { collectCursorPages } from "./App";

describe("Gallery/queue cursor pagination", () => {
  it("walks 100 job/history rows without dropping or duplicating a cursor page", async () => {
    const rows = Array.from({ length: 100 }, (_, index) => ({ id: `row_${index}` }));
    const calls: Array<string | undefined> = [];
    const load = vi.fn(async (cursor?: string) => {
      calls.push(cursor);
      const offset = cursor ? Number(cursor) : 0;
      const page = rows.slice(offset, offset + 25);
      return { items: page, nextCursor: offset + page.length < rows.length ? String(offset + page.length) : undefined, hasMore: offset + page.length < rows.length };
    });
    const result = await collectCursorPages(load);
    expect(result).toEqual(rows);
    expect(calls).toEqual([undefined, "25", "50", "75"]);
    expect(new Set(result.map((row) => row.id)).size).toBe(100);
  });
});
