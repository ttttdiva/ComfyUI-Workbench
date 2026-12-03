import type { GenerationReferencePin } from "../api/assistantEditingTypes";
import type { ImageGenerationSemantics } from "../api/imageGenerationTypes";

/** 明示的な局所指示だけを検出する。座標や目の位置を推測しない。 */
export function requestsMaskedEdit(instruction = ""): boolean {
  if (segmentationTarget(instruction)) return true;
  return /(?:目|眼|口|顔|表情|髪|背景|この部分|選択範囲|指定範囲|領域)(?:.{0,12})(?:だけ|のみ)|(?:この部分|選択範囲|指定範囲)(?:.{0,12})(?:修正|変更)|\bonly\b.{0,35}\b(?:eyes?|mouth|face|expression|hair|background|selected|masked|area|region)\b|\b(?:selected|masked)\s+(?:area|region)\b|\bkeep\b.{0,45}\b(?:unchanged|the same)\b/i.test(instruction);
}

/** 意味対象を既存open-vocabulary detectorへ渡す。画像座標は作らない。 */
export function segmentationTarget(instruction = ""): string | undefined {
  const local = /だけ|のみ|他(?:を|は|の部分)|残り|\bonly\b|\b(?:everything|anything) else\b/i.test(instruction);
  if (!local) return undefined;
  const terms: Array<[RegExp, string]> = [[/両?目|眼|\beyes?\b/i,"eyes"], [/口|\bmouth\b/i,"mouth"], [/髪|\bhair\b/i,"hair"], [/顔|\bface\b/i,"face"], [/服|衣装|\b(?:shirt|clothing)\b/i,"clothing"], [/背景|\bbackground\b/i,"background"], [/手|\bhands?\b/i,"hands"], [/足|脚|\blegs?\b/i,"legs"]];
  const changed = instruction.split(/他(?:を|は)|残り|[、;]|\bkeep\b|\bpreserve\b/i)[0].replace(/(?:を|は).*/, "");
  const targets = terms.filter(([pattern]) => pattern.test(changed)).map(([, target]) => target);
  if (targets.length) return targets.join(" and ");
  const quoted = changed.match(/[「『]([^」』]{1,100})[」』](?:だけ|のみ)/);
  if (quoted) return quoted[1];
  return changed.match(/\bonly\s+(?:the\s+)?([\w -]{1,100}?)(?:[.,]|\s+(?:to|into|and)\b|$)/i)?.[1]?.trim();
}

export function maskedEditIssue(settings: Record<string, unknown>, references: GenerationReferencePin[]): string | undefined {
  const context = settings.preview_conversation_context as { edit_scope?: string; target_reference?: GenerationReferencePin } | undefined;
  if (context?.edit_scope !== "masked") return undefined;
  const inpaint = (settings.image_semantics as ImageGenerationSemantics | undefined)?.inpaint;
  if (!inpaint || inpaint.assetId !== context.target_reference?.reference_id || inpaint.addOriginalImage !== true) return "局所編集には現在の画像のマスクが必要です。Inpaint対応モデルを選び、編集範囲を指定してください。";
  const pinned = (id: string, role?: string) => references.some(pin => pin.source_type === "asset" && pin.reference_id === id && /^[a-f0-9]{64}$/i.test(pin.checksum) && (!role || pin.role === role));
  if (inpaint.assetId === inpaint.maskAssetId || !pinned(inpaint.assetId) || !pinned(inpaint.maskAssetId, "mask")) return "画像とマスクの不変参照が不足しています。現在の画像でマスクを保存し直してください。";
  return undefined;
}
