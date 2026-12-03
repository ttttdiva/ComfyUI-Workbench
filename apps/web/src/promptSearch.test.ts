import { describe, expect, it } from "vitest";
import { dedupeHistoryPrompts, parseTagList, searchPrompts, type PromptSearchEntry } from "./promptSearch";

const entries: PromptSearchEntry[] = [
  { id: "h1", source: "history", prompt: "1girl, blue_hair, smile", createdAt: "2026-01-01" },
  { id: "h2", source: "history", prompt: "1girl, blue_hair, smile", createdAt: "2026-01-03" },
  { id: "h3", source: "history", prompt: "1boy, (red hair:1.2), angry", createdAt: "2026-01-02" },
  { id: "l1", source: "library", prompt: "{red|blue} hair, smile", label: "Hair colors" },
];

describe("prompt search", () => {
  it("dedupes identical history prompts and keeps the newest", () => {
    const deduped = dedupeHistoryPrompts(entries.filter((entry) => entry.source === "history"));
    expect(deduped).toHaveLength(2);
    expect(deduped.find((entry) => entry.prompt.startsWith("1girl"))).toMatchObject({ id: "h2", count: 2 });
  });

  it("filters by include/exclude tags (weight-insensitive), text and source", () => {
    expect(searchPrompts(entries, { include: parseTagList("red hair") }).map((entry) => entry.id)).toEqual(["h3"]);
    expect(searchPrompts(entries, { include: ["smile"], exclude: ["1girl"] }).map((entry) => entry.id)).toEqual(["l1"]);
    expect(searchPrompts(entries, { text: "hair colors" }).map((entry) => entry.id)).toEqual(["l1"]);
    expect(searchPrompts(entries, { sources: ["library"] }).map((entry) => entry.id)).toEqual(["l1"]);
    expect(parseTagList("Blue Hair、 smile")).toEqual(["blue hair", "smile"]);
  });
});
