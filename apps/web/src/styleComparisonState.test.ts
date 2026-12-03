import { describe, expect, it } from "vitest";
import { comparisonCellCount, latestSuccessful, parseComparisonSeeds, toggleOrdered } from "./styleComparisonState";

describe("Style Compare state", () => {
  it("preserves zero and full uint63 decimal strings", () => {
    expect(parseComparisonSeeds("0, 9007199254740993, 9223372036854775807")).toEqual(["0", "9007199254740993", "9223372036854775807"]);
  });
  it.each(["-1", "1.1", "1e4", "01", "9223372036854775808", "1,1", "1,2,3,4,5,6,7,8,9"])("rejects %s", (text) => expect(() => parseComparisonSeeds(text)).toThrow());
  it("leaves random shared seed selection on the server", () => expect(parseComparisonSeeds("  ")).toEqual([]));
  it("bounds the cell matrix before a request", () => {
    expect(comparisonCellCount(64, 2)).toBe(128);
    expect(comparisonCellCount(3, 0)).toBe(3);
    expect(() => comparisonCellCount(64, 8)).toThrow();
  });
  it("keeps explicit selection order", () => {
    expect(toggleOrdered(["b", "a"], "c")).toEqual(["b", "a", "c"]);
    expect(toggleOrdered(["b", "a"], "b")).toEqual(["a"]);
  });
  it("keeps a successful output when a newer attempt fails", () => {
    const rows = [{ ordinal: 1, job: { status: "succeeded", outputVersionId: "outv_saved" } }, { ordinal: 2, job: { status: "failed" } }];
    expect(latestSuccessful(rows)?.ordinal).toBe(1);
    expect(rows.map((r) => r.ordinal)).toEqual([1, 2]);
  });
});
