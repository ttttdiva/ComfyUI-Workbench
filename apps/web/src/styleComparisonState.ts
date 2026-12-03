/** Pure UI selection/replay logic. Never compiles a prompt or chooses a seed. */
export function parseComparisonSeeds(text: string): string[] {
  if (!text.trim()) return [];
  const tokens = text.split(/[\s,]+/).filter(Boolean);
  if (tokens.length > 8) throw new Error("Seedは最大8個です。");
  const result = tokens.map((token) => {
    if (!/^(0|[1-9][0-9]{0,18})$/.test(token) || BigInt(token) > 9223372036854775807n) {
      throw new Error("Seedは0〜9223372036854775807の整数です。");
    }
    return token;
  });
  if (new Set(result).size !== result.length) throw new Error("Seedが重複しています。");
  return result;
}
export function comparisonCellCount(styleCount: number, seedCount: number): number {
  if (!Number.isInteger(styleCount) || styleCount < 1 || styleCount > 64) throw new Error("Styleは1〜64件選択してください。");
  if (!Number.isInteger(seedCount) || seedCount < 0 || seedCount > 8) throw new Error("Seed数が不正です。");
  const count = styleCount * Math.max(seedCount, 1);
  if (count > 128) throw new Error("一括比較は最大128セルです。");
  return count;
}
export function toggleOrdered(values: string[], value: string): string[] {
  return values.includes(value) ? values.filter((x) => x !== value) : [...values, value];
}
export function latestSuccessful<T extends { ordinal: number; job?: { status: string; outputVersionId?: string } }>(values: T[]): T | undefined {
  return [...values].sort((a, b) => b.ordinal - a.ordinal).find((a) => a.job?.status === "succeeded" && a.job.outputVersionId);
}
export function operationKey(): string {
  return `style-${crypto.randomUUID()}`;
}
