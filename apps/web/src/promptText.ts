/**
 * Provider-neutral prompt text operations used by Prompt Tools.
 *
 * Every operation works on plain text and returns a new string plus the
 * selection that should follow it.  Tokens are split only at top-level commas
 * and line breaks, so weighted groups `(a, b:1.2)`, NovelAI `{a}` /
 * `1.2::a, b::`, LoRA tags `<lora:x:0.8>`, and the Variation template syntax
 * (`{a|b}`, `__path__`, `${name}`) are treated as one opaque tag and are never
 * rewritten internally.
 */

export type PromptWeightSyntax = "a1111" | "novelai";

export interface PromptTextEdit {
  text: string;
  selectionStart: number;
  selectionEnd: number;
}

export interface PromptToken {
  /** Raw token text including surrounding whitespace. */
  raw: string;
  /** Trimmed token text. */
  text: string;
  start: number;
  end: number;
  /** Absolute offsets of the trimmed text. */
  textStart: number;
  textEnd: number;
  line: number;
}

export const PROMPT_COMMENT_PREFIX = "//";

const OPEN_TO_CLOSE: Record<string, string> = { "(": ")", "[": "]", "{": "}", "<": ">" };
const CLOSERS = new Set(Object.values(OPEN_TO_CLOSE));

/** Emoticon tags (`>_<`, `:)`, `;(`) and bare comparison signs are literal
 * text, not groups. Only `<lora:...>`-style extra-network tags open `<`. */
function isLiteralBracket(text: string, index: number): boolean {
  const char = text[index];
  if (char === "<") return !/^<(?:lora|lyco|lycoris|hypernet|embedding|wlr):/i.test(text.slice(index, index + 12));
  if (char === ">") return false;
  if (char === "(" || char === ")") {
    const previous = text[index - 1] ?? "";
    const next = text[index + 1] ?? "";
    return (previous === ":" || previous === ";") && (next === "" || next === "," || /\s/.test(next));
  }
  return false;
}

/** Split prompt text into top-level tokens. Commas inside brackets or
 * `n::...::` NovelAI weight spans do not split. Newlines always split so a
 * line-oriented prompt keeps its structure. */
export function splitPromptTokens(text: string): PromptToken[] {
  const tokens: PromptToken[] = [];
  const stack: string[] = [];
  let numericSpan = false;
  let start = 0;
  let line = 0;
  let tokenLine = 0;
  const push = (end: number) => {
    const raw = text.slice(start, end);
    const leading = raw.length - raw.trimStart().length;
    const trimmed = raw.trim();
    tokens.push({ raw, text: trimmed, start, end, textStart: start + leading, textEnd: start + leading + trimmed.length, line: tokenLine });
  };
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === "\\") { index += 1; continue; }
    if (isLiteralBracket(text, index)) continue;
    if (char in OPEN_TO_CLOSE) { stack.push(OPEN_TO_CLOSE[char]); continue; }
    if (CLOSERS.has(char)) {
      if (stack.length && stack[stack.length - 1] === char) stack.pop();
      continue;
    }
    if (char === ":" && text[index + 1] === ":" && stack.length === 0) {
      // `1.2::` opens and a bare `::` closes a NovelAI numeric weight span.
      const before = text.slice(start, index).trim();
      if (!numericSpan && /^-?\d+(?:\.\d+)?$/.test(before.split(/[,\n]/).pop()?.trim() ?? "")) numericSpan = true;
      else if (numericSpan) numericSpan = false;
      index += 1;
      continue;
    }
    if ((char === "," && stack.length === 0 && !numericSpan) || char === "\n") {
      push(index);
      start = index + 1;
      if (char === "\n") { line += 1; stack.length = 0; numericSpan = false; }
      tokenLine = line;
    }
  }
  push(text.length);
  return tokens;
}

/** Dictionary / dedupe key: weights and brackets removed, `_` and spaces
 * unified, case-folded. Template expressions keep their raw form. */
export function promptTagKey(token: string): string {
  let value = token.trim();
  if (isTemplateExpression(value)) return value;
  const numeric = /^-?\d+(?:\.\d+)?::([\s\S]*?)(?:::)?$/.exec(value);
  if (numeric) value = numeric[1];
  for (let guard = 0; guard < 16; guard += 1) {
    const weighted = /^\(([\s\S]*):\s*-?\d+(?:\.\d+)?\)$/.exec(value);
    if (weighted) { value = weighted[1].trim(); continue; }
    const wrapped = /^([({[])([\s\S]*)([)}\]])$/.exec(value);
    if (wrapped && OPEN_TO_CLOSE[wrapped[1]] === wrapped[3] && balanced(wrapped[2])) { value = wrapped[2].trim(); continue; }
    break;
  }
  return value.replace(/\\([()[\]{}])/g, "$1").replace(/[_\s]+/g, " ").trim().toLocaleLowerCase();
}

function balanced(value: string): boolean {
  const stack: string[] = [];
  for (let index = 0; index < value.length; index += 1) {
    const char = value[index];
    if (char === "\\") { index += 1; continue; }
    if (char in OPEN_TO_CLOSE) stack.push(OPEN_TO_CLOSE[char]);
    else if (CLOSERS.has(char)) { if (stack.pop() !== char) return false; }
  }
  return stack.length === 0;
}

/** Variation template expressions (`{a|b}`, `__x__`, `${x}`) are resolved by
 * the server and must never be deduplicated or reweighted as literal tags. */
export function isTemplateExpression(value: string): boolean {
  return /\$\{|__[A-Za-z0-9][^\s]*__|\{[^{}]*\|[^{}]*\}/.test(value);
}

export function isCommentLine(line: string): boolean {
  return line.trimStart().startsWith(PROMPT_COMMENT_PREFIX);
}

/** Remove Prompt Tools comment lines before a prompt is sent to a provider. */
export function stripPromptComments(text: string): string {
  if (!text.includes(PROMPT_COMMENT_PREFIX)) return text;
  return text.split("\n").filter((line) => !isCommentLine(line)).join("\n");
}

function lineRange(text: string, start: number, end: number): { from: number; to: number } {
  const from = text.lastIndexOf("\n", Math.max(0, start - 1)) + 1;
  const effectiveEnd = end > start && text[end - 1] === "\n" ? end - 1 : end;
  const nextBreak = text.indexOf("\n", effectiveEnd);
  return { from: start > 0 && text[start - 1] === "\n" ? start : from, to: nextBreak < 0 ? text.length : nextBreak };
}

/** Toggle `//` on every line touched by the selection. */
export function toggleCommentLines(text: string, selectionStart: number, selectionEnd: number): PromptTextEdit {
  const { from, to } = lineRange(text, selectionStart, selectionEnd);
  const lines = text.slice(from, to).split("\n");
  const content = lines.filter((line) => line.trim());
  const uncomment = content.length > 0 && content.every(isCommentLine);
  const next = lines.map((line) => {
    if (!line.trim()) return line;
    if (uncomment) return line.replace(/^(\s*)\/\/ ?/, "$1");
    const indent = /^\s*/.exec(line)?.[0] ?? "";
    return `${indent}${PROMPT_COMMENT_PREFIX} ${line.slice(indent.length)}`;
  }).join("\n");
  const result = text.slice(0, from) + next + text.slice(to);
  return { text: result, selectionStart: from, selectionEnd: from + next.length };
}

function joinTokens(tokens: string[]): string {
  return tokens.filter((item) => item.length > 0).join(", ");
}

function mapLines(text: string, transform: (line: string) => string): string {
  return text.split("\n").map((line) => (isCommentLine(line) ? line : transform(line))).join("\n");
}

/** Collapse repeated spaces, trim tokens, and drop empty tokens. Comment lines
 * are preserved verbatim; blank lines are kept (at most one in a row). */
export function cleanPromptWhitespace(text: string): string {
  const cleaned = mapLines(text, (line) => {
    if (!line.trim()) return "";
    const tokens = splitPromptTokens(line).map((token) => token.text.replace(/[ \t\u3000]+/g, " "));
    const trailingComma = /,\s*$/.test(line);
    const joined = joinTokens(tokens);
    return trailingComma && joined ? `${joined},` : joined;
  });
  return cleaned.replace(/\n{3,}/g, "\n\n").replace(/^\n+|\n+$/g, "");
}

/** Normalize delimiters to `, ` and full-width commas to ASCII commas. */
export function normalizePromptDelimiters(text: string): string {
  return cleanPromptWhitespace(mapLines(text, (line) => line.replace(/，/g, ",")));
}

/** Remove later duplicates of the same literal tag (weight-insensitive).
 * Template expressions and comment lines are never removed. */
export function dedupePromptTags(text: string): { text: string; removed: string[] } {
  const seen = new Set<string>();
  const removed: string[] = [];
  const next = mapLines(text, (line) => {
    if (!line.trim()) return line;
    const trailingComma = /,\s*$/.test(line);
    const kept: string[] = [];
    for (const token of splitPromptTokens(line)) {
      if (!token.text) continue;
      if (isTemplateExpression(token.text)) { kept.push(token.text); continue; }
      const key = promptTagKey(token.text);
      if (key && seen.has(key)) { removed.push(token.text); continue; }
      if (key) seen.add(key);
      kept.push(token.text);
    }
    const joined = joinTokens(kept);
    return trailingComma && joined ? `${joined},` : joined;
  });
  return { text: next.replace(/\n{3,}/g, "\n\n"), removed };
}

/** One tag per line (comment lines untouched). */
export function splitPromptToLines(text: string): string {
  return text.split("\n").flatMap((line) => (isCommentLine(line) ? [line] : splitPromptTokens(line).map((token) => token.text).filter(Boolean))).join("\n");
}

/** Join non-comment lines into comma-separated blocks separated by blank lines. */
export function joinPromptLines(text: string): string {
  const blocks: string[] = [];
  let current: string[] = [];
  const flush = () => { if (current.length) blocks.push(joinTokens(current)); current = []; };
  for (const line of text.split("\n")) {
    if (isCommentLine(line)) { flush(); blocks.push(line); continue; }
    if (!line.trim()) { flush(); blocks.push(""); continue; }
    current.push(...splitPromptTokens(line).map((token) => token.text).filter(Boolean));
  }
  flush();
  return blocks.join("\n").replace(/\n{3,}/g, "\n\n").replace(/^\n+|\n+$/g, "");
}

function tokenAt(text: string, position: number): PromptToken | undefined {
  const tokens = splitPromptTokens(text);
  return tokens.find((token) => position >= token.start && position <= token.end && token.text) ?? tokens.find((token) => position >= token.start && position <= token.end);
}

function roundWeight(value: number): number {
  return Math.round(value * 100) / 100;
}

function formatWeight(value: number): string {
  return String(roundWeight(value));
}

/** Change the weight of the selection (or the tag under the cursor).
 * A1111/Comfy: `(tag:1.1)`. NovelAI V4+: `1.1::tag::`. Reaching 1.0 unwraps. */
export function adjustPromptWeight(text: string, selectionStart: number, selectionEnd: number, delta: number, syntax: PromptWeightSyntax): PromptTextEdit {
  let start = selectionStart;
  let end = selectionEnd;
  if (start === end) {
    const token = tokenAt(text, start);
    if (!token || !token.text) return { text, selectionStart, selectionEnd };
    start = token.textStart;
    end = token.textEnd;
  } else {
    const raw = text.slice(start, end);
    start += raw.length - raw.trimStart().length;
    end -= raw.length - raw.trimEnd().length;
  }
  const target = text.slice(start, end);
  if (!target || isCommentLine(target) || target.includes("\n")) return { text, selectionStart, selectionEnd };
  let inner = target;
  let weight = 1;
  if (syntax === "a1111") {
    const match = /^\(([\s\S]*):\s*(-?\d+(?:\.\d+)?)\)$/.exec(target);
    if (match) { inner = match[1]; weight = Number(match[2]); }
  } else {
    const match = /^(-?\d+(?:\.\d+)?)::([\s\S]*?)::$/.exec(target);
    if (match) { inner = match[2]; weight = Number(match[1]); }
  }
  const nextWeight = roundWeight(weight + delta);
  const replacement = Math.abs(nextWeight - 1) < 1e-9
    ? inner
    : syntax === "a1111" ? `(${inner}:${formatWeight(nextWeight)})` : `${formatWeight(nextWeight)}::${inner}::`;
  const next = text.slice(0, start) + replacement + text.slice(end);
  return { text: next, selectionStart: start, selectionEnd: start + replacement.length };
}

/** Move the tag under the cursor one position earlier/later on its line. */
export function movePromptTag(text: string, cursor: number, direction: -1 | 1): PromptTextEdit {
  const lineStart = text.lastIndexOf("\n", Math.max(0, cursor - 1)) + 1;
  const lineEndIndex = text.indexOf("\n", cursor);
  const lineEnd = lineEndIndex < 0 ? text.length : lineEndIndex;
  const line = text.slice(lineStart, lineEnd);
  if (isCommentLine(line)) return { text, selectionStart: cursor, selectionEnd: cursor };
  const tokens = splitPromptTokens(line).filter((token) => token.text);
  const local = cursor - lineStart;
  const index = tokens.findIndex((token) => local >= token.start && local <= token.end);
  const target = index + direction;
  if (index < 0 || target < 0 || target >= tokens.length) return { text, selectionStart: cursor, selectionEnd: cursor };
  const texts = tokens.map((token) => token.text);
  [texts[index], texts[target]] = [texts[target], texts[index]];
  const trailingComma = /,\s*$/.test(line);
  const nextLine = joinTokens(texts) + (trailingComma ? "," : "");
  const offset = texts.slice(0, target).reduce((sum, item) => sum + item.length + 2, 0);
  const next = text.slice(0, lineStart) + nextLine + text.slice(lineEnd);
  return { text: next, selectionStart: lineStart + offset, selectionEnd: lineStart + offset + texts[target].length };
}

/** Move the selected lines one line up/down. */
export function movePromptLines(text: string, selectionStart: number, selectionEnd: number, direction: -1 | 1): PromptTextEdit {
  const lines = text.split("\n");
  const startLine = text.slice(0, selectionStart).split("\n").length - 1;
  const endLine = text.slice(0, Math.max(selectionStart, selectionEnd > selectionStart && text[selectionEnd - 1] === "\n" ? selectionEnd - 1 : selectionEnd)).split("\n").length - 1;
  if ((direction < 0 && startLine === 0) || (direction > 0 && endLine >= lines.length - 1)) return { text, selectionStart, selectionEnd };
  const block = lines.slice(startLine, endLine + 1);
  lines.splice(startLine, block.length);
  const insertAt = startLine + direction;
  lines.splice(insertAt, 0, ...block);
  const next = lines.join("\n");
  const newStart = lines.slice(0, insertAt).reduce((sum, item) => sum + item.length + 1, 0);
  return { text: next, selectionStart: newStart, selectionEnd: newStart + block.join("\n").length };
}

export interface PromptSearchOptions {
  caseSensitive?: boolean;
  /** Match only whole comma/line-delimited tags (weight-insensitive). */
  wholeTag?: boolean;
}

export interface PromptSearchMatch {
  start: number;
  end: number;
}

export function findPromptMatches(text: string, query: string, options: PromptSearchOptions = {}): PromptSearchMatch[] {
  if (!query) return [];
  if (options.wholeTag) {
    const key = promptTagKey(query);
    return splitPromptTokens(text)
      .filter((token) => token.text && (options.caseSensitive ? token.text === query.trim() : promptTagKey(token.text) === key))
      .map((token) => ({ start: token.textStart, end: token.textEnd }));
  }
  const haystack = options.caseSensitive ? text : text.toLocaleLowerCase();
  const needle = options.caseSensitive ? query : query.toLocaleLowerCase();
  const matches: PromptSearchMatch[] = [];
  let index = haystack.indexOf(needle);
  while (index >= 0 && matches.length < 10_000) {
    matches.push({ start: index, end: index + needle.length });
    index = haystack.indexOf(needle, index + Math.max(1, needle.length));
  }
  return matches;
}

export function replacePromptMatch(text: string, match: PromptSearchMatch, replacement: string): PromptTextEdit {
  const next = text.slice(0, match.start) + replacement + text.slice(match.end);
  return { text: next, selectionStart: match.start, selectionEnd: match.start + replacement.length };
}

export function replaceAllPromptMatches(text: string, query: string, replacement: string, options: PromptSearchOptions = {}): { text: string; count: number } {
  const matches = findPromptMatches(text, query, options);
  if (!matches.length) return { text, count: 0 };
  let result = "";
  let cursor = 0;
  for (const match of matches) {
    result += text.slice(cursor, match.start) + replacement;
    cursor = match.end;
  }
  result += text.slice(cursor);
  return { text: options.wholeTag ? cleanPromptWhitespace(result) : result, count: matches.length };
}

/** The token being typed at `cursor`, for autocomplete. Returns undefined
 * inside template expressions, comment lines, or LoRA tags. */
export function activePromptFragment(text: string, cursor: number): { query: string; start: number; end: number } | undefined {
  const lineStart = text.lastIndexOf("\n", Math.max(0, cursor - 1)) + 1;
  if (isCommentLine(text.slice(lineStart, cursor))) return undefined;
  const token = tokenAt(text, cursor);
  if (!token) return undefined;
  const typed = text.slice(token.textStart, Math.max(token.textStart, cursor));
  if (!typed || typed.startsWith("/") || /[<>$|]|__/.test(typed)) return undefined;
  // Strip leading weight/bracket syntax so `(blue h` completes `blue hair`.
  const leading = /^(?:-?\d+(?:\.\d+)?::|[({[]+)*/.exec(typed)?.[0] ?? "";
  const query = typed.slice(leading.length);
  if (/[)}\]:]/.test(query)) return undefined;
  return { query, start: token.textStart + leading.length, end: cursor };
}

/** Insert a completed tag, replacing the fragment being typed. */
export function insertCompletedTag(text: string, fragment: { start: number; end: number }, tag: string): PromptTextEdit {
  const after = text.slice(fragment.end);
  const restOfToken = /^[^,\n)}\]]*/.exec(after)?.[0] ?? "";
  const tail = text.slice(fragment.end + restOfToken.length);
  const needsDelimiter = !/^\s*[,\n)}\]:]/.test(tail);
  const insertion = needsDelimiter ? `${tag}, ` : tag;
  const next = text.slice(0, fragment.start) + insertion + tail;
  const position = fragment.start + insertion.length;
  return { text: next, selectionStart: position, selectionEnd: position };
}

/** Tag keys present in the prompt, in order, used for related-tag context. */
export function promptTagKeys(text: string): string[] {
  const keys: string[] = [];
  for (const line of text.split("\n")) {
    if (isCommentLine(line)) continue;
    for (const token of splitPromptTokens(line)) {
      if (!token.text || isTemplateExpression(token.text)) continue;
      const key = promptTagKey(token.text);
      if (key && !keys.includes(key)) keys.push(key);
    }
  }
  return keys;
}

/** Tag key at the cursor, or the nearest preceding tag. */
export function promptTagKeyAt(text: string, cursor: number): string | undefined {
  const tokens = splitPromptTokens(text).filter((token) => token.text && !isTemplateExpression(token.text));
  const lineOf = (position: number) => text.slice(0, position).split("\n").length - 1;
  const lines = text.split("\n");
  const usable = tokens.filter((token) => !isCommentLine(lines[lineOf(token.textStart)] ?? ""));
  const current = usable.find((token) => cursor >= token.start && cursor <= token.end);
  const token = current ?? [...usable].reverse().find((item) => item.end <= cursor);
  return token ? promptTagKey(token.text) || undefined : undefined;
}

/** Escape literal prompt text so the Variation template engine renders it
 * verbatim (NovelAI `{emphasis}` must not become a one-option choice). */
export function escapeTemplateLiteral(text: string): string {
  return text.replace(/\\/g, "\\\\").replace(/([{}|])/g, "\\$1").replace(/\$\{/g, "\\${").replace(/__(?=[A-Za-z0-9@])/g, "\\_\\_");
}
