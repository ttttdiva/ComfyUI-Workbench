import { describe, expect, it } from "vitest";
import {
  activePromptFragment,
  adjustPromptWeight,
  cleanPromptWhitespace,
  dedupePromptTags,
  findPromptMatches,
  insertCompletedTag,
  joinPromptLines,
  movePromptLines,
  movePromptTag,
  normalizePromptDelimiters,
  promptTagKey,
  promptTagKeyAt,
  promptTagKeys,
  replaceAllPromptMatches,
  splitPromptToLines,
  splitPromptTokens,
  stripPromptComments,
  toggleCommentLines,
} from "./promptText";

describe("prompt tokenizer", () => {
  it("keeps weighted groups, NovelAI spans, LoRA tags and templates intact", () => {
    const text = "1girl, (red hair, ribbon:1.2), 1.3::blue eyes, smile::, <lora:style:0.8>, {cat|dog}, __outfit/all__";
    expect(splitPromptTokens(text).map((token) => token.text)).toEqual([
      "1girl",
      "(red hair, ribbon:1.2)",
      "1.3::blue eyes, smile::",
      "<lora:style:0.8>",
      "{cat|dog}",
      "__outfit/all__",
    ]);
  });

  it("treats emoticon tags as literal text", () => {
    expect(splitPromptTokens(">_<, :), smile").map((token) => token.text)).toEqual([">_<", ":)", "smile"]);
  });

  it("builds weight-insensitive tag keys", () => {
    expect(promptTagKey("(Blue_Hair:1.2)")).toBe("blue hair");
    expect(promptTagKey("{{blue hair}}")).toBe("blue hair");
    expect(promptTagKey("1.2::blue hair::")).toBe("blue hair");
    expect(promptTagKey("\\(cosplay\\)")).toBe("(cosplay)");
  });
});

describe("prompt formatting", () => {
  it("removes duplicate literal tags but not template expressions or comments", () => {
    const result = dedupePromptTags("1girl, blue_hair, smile\n// smile\nBlue Hair, (smile:1.2), {a|b}, {a|b}");
    expect(result.text).toBe("1girl, blue_hair, smile\n// smile\n{a|b}, {a|b}");
    expect(result.removed).toEqual(["Blue Hair", "(smile:1.2)"]);
  });

  it("cleans whitespace and delimiters without touching comment lines", () => {
    expect(cleanPromptWhitespace("a ,  b,,  c   d ,\n\n\n// keep  ,  this\n  e  ")).toBe("a, b, c d,\n\n// keep  ,  this\ne");
    expect(normalizePromptDelimiters("a，b ,c")).toBe("a, b, c");
  });

  it("splits and joins lines", () => {
    expect(splitPromptToLines("a, b\n// c, d\ne")).toBe("a\nb\n// c, d\ne");
    expect(joinPromptLines("a\nb\n\nc\n// x\nd")).toBe("a, b\n\nc\n// x\nd");
  });

  it("toggles comments on selected lines and strips them for execution", () => {
    const text = "a, b\nc\nd";
    const commented = toggleCommentLines(text, 0, 6);
    expect(commented.text).toBe("// a, b\n// c\nd");
    expect(toggleCommentLines(commented.text, 0, commented.selectionEnd).text).toBe(text);
    expect(stripPromptComments(commented.text)).toBe("d");
  });
});

describe("weights and movement", () => {
  it("adjusts A1111 weights around the cursor tag and unwraps at 1.0", () => {
    const up = adjustPromptWeight("1girl, smile", 9, 9, 0.1, "a1111");
    expect(up.text).toBe("1girl, (smile:1.1)");
    const down = adjustPromptWeight(up.text, up.selectionStart, up.selectionEnd, -0.1, "a1111");
    expect(down.text).toBe("1girl, smile");
  });

  it("adjusts NovelAI numeric weights on a selection", () => {
    const text = "1girl, blue hair";
    const start = text.indexOf("blue");
    const edit = adjustPromptWeight(text, start, text.length, 0.2, "novelai");
    expect(edit.text).toBe("1girl, 1.2::blue hair::");
    expect(adjustPromptWeight(edit.text, edit.selectionStart, edit.selectionEnd, -0.1, "novelai").text).toBe("1girl, 1.1::blue hair::");
  });

  it("moves tags within a line and lines within the prompt", () => {
    expect(movePromptTag("a, b, c", 3, 1).text).toBe("a, c, b");
    expect(movePromptTag("a, b, c", 0, -1).text).toBe("a, b, c");
    expect(movePromptLines("one\ntwo\nthree", 4, 4, -1).text).toBe("two\none\nthree");
    expect(movePromptLines("one\ntwo\nthree", 0, 0, 1).text).toBe("two\none\nthree");
  });
});

describe("search and replace", () => {
  it("finds substrings and whole tags", () => {
    const text = "blue hair, light blue, (blue:1.2)";
    expect(findPromptMatches(text, "blue")).toHaveLength(3);
    expect(findPromptMatches(text, "blue", { wholeTag: true })).toEqual([{ start: 23, end: 33 }]);
  });

  it("replaces all matches", () => {
    expect(replaceAllPromptMatches("Cat, cat, dog", "cat", "fox")).toEqual({ text: "fox, fox, dog", count: 2 });
    expect(replaceAllPromptMatches("cat, dog", "cat", "cat", { caseSensitive: true }).count).toBe(1);
    expect(replaceAllPromptMatches("cat, (dog:1.2), bird", "dog", "", { wholeTag: true }).text).toBe("cat, bird");
  });
});

describe("autocomplete helpers", () => {
  it("returns the fragment being typed, skipping weight prefixes", () => {
    expect(activePromptFragment("1girl, (blue h", 14)).toEqual({ query: "blue h", start: 8, end: 14 });
    expect(activePromptFragment("// comm", 7)).toBeUndefined();
    expect(activePromptFragment("__outf", 6)).toBeUndefined();
  });

  it("inserts a completed tag and a delimiter", () => {
    const edit = insertCompletedTag("1girl, blu", { start: 7, end: 10 }, "blue hair");
    expect(edit.text).toBe("1girl, blue hair, ");
    expect(insertCompletedTag("blu, smile", { start: 0, end: 3 }, "blue hair").text).toBe("blue hair, smile");
  });

  it("collects tag keys for related-tag context", () => {
    expect(promptTagKeys("1girl, Blue_Hair\n// ignored\n{a|b}, smile")).toEqual(["1girl", "blue hair", "smile"]);
    expect(promptTagKeyAt("1girl, blue hair, ", 18)).toBe("blue hair");
  });
});

describe("template literal escaping", () => {
  it("escapes choice braces, pipes, variables and references", async () => {
    const { escapeTemplateLiteral } = await import("./promptText");
    expect(escapeTemplateLiteral("{best quality}, a|b, ${x}, __tag__")).toBe("\\{best quality\\}, a\\|b, $\\{x\\}, \\_\\_tag__");
  });
});
