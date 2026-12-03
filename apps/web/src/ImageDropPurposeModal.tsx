import { useEffect, useMemo, useState } from "react";
import { Dialog } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import { StudioIcon } from "./StudioIcon";
import type { ImageControlOption, ImageControlSpec, ImageModelSelection } from "./api/imageGenerationTypes";
import { useLocale } from "./i18n";

export type ImageInputPurpose = "image-to-image" | "inpaint" | "tag-estimation" | "reference" | "material";
export type ImageReferenceSubtype = "reference" | "vibe" | "animaref" | "anima_adapter_v2" | "snapref" | "anytest";
export type TagEstimationEngine = "tagger" | "vision";

export interface ImageDropPurposeDecision {
  purpose: ImageInputPurpose;
  referenceSubtype?: ImageReferenceSubtype;
  tagEstimationEngine?: TagEstimationEngine;
  materialCategory?: "character" | "style" | "outfit";
}

export interface ImageDropPurposeModalProps {
  open: boolean;
  files: File[];
  selectedImageModel?: ImageModelSelection;
  modelControls?: readonly ImageControlSpec[];
  generationSettings?: Readonly<Record<string, unknown>>;
  hasExistingBase?: boolean;
  hasExistingInpaint?: boolean;
  existingReferenceCount?: number;
  maxReferenceAssets?: number;
  taggerAvailable?: boolean;
  visionAvailable?: boolean;
  onClose: () => void;
  onApply: (decision: ImageDropPurposeDecision) => void;
}

function createSafePreviewUrl(file: File): string {
  if (typeof URL.createObjectURL === "function") return URL.createObjectURL(file);
  return `data:${file.type || "image/*"};name=${encodeURIComponent(file.name || "inline-image")}`;
}

function revokeSafePreviewUrl(url: string): void {
  if (typeof URL.revokeObjectURL === "function" && url.startsWith("blob:")) {
    URL.revokeObjectURL(url);
  }
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ImageDropPurposeModal({
  open,
  files,
  selectedImageModel,
  modelControls = [],
  generationSettings = {},
  hasExistingBase = false,
  hasExistingInpaint = false,
  taggerAvailable = false,
  visionAvailable = false,
  onClose,
  onApply,
}: ImageDropPurposeModalProps) {
  const { t } = useLocale();
  const modelLabel = selectedImageModel?.label || t("image.selectModel", "画像モデル");

  // Capabilities 判定
  const supportsI2i = Boolean(selectedImageModel?.structuredCapabilities?.imageToImage);
  const supportsInpaint = Boolean(
    selectedImageModel?.structuredCapabilities?.inpaintMode &&
    selectedImageModel.structuredCapabilities.inpaintMode !== "unsupported"
  );
  const supportsVibe = Boolean(
    selectedImageModel?.structuredCapabilities?.vibeTransfer
    && (selectedImageModel?.structuredCapabilities?.maxVibes ?? 0) > 0
  );

  const refModeControl = modelControls.find((c) => c.id === "reference_mode");
  const refPatchControl = modelControls.find((c) => c.id === "reference_patch_id");

  const referenceSlotsAvailable = (selectedImageModel?.maxReferenceAssets ?? 0) > 0;

  const hasSnaprefOption = Boolean(
    referenceSlotsAvailable
    && refModeControl?.options?.some((o: ImageControlOption) => ["anima_snapref_char", "anima_snapref_v2s"].includes(o.value) && o.enabled !== false)
  );
  const hasAnimaAdapterV2Option = Boolean(
    referenceSlotsAvailable
    && refModeControl?.options?.some((o: ImageControlOption) => o.value === "anima_ref_adapter_v2" && o.enabled !== false)
  );
  const hasAnimarefOption = Boolean(
    referenceSlotsAvailable
    && refModeControl?.options?.some((o: ImageControlOption) => o.value === "anima_lllite" && o.enabled !== false)
    && refPatchControl?.options?.some((o: ImageControlOption) => o.value === "anima_kawai_inpaint_lllite" && o.enabled !== false)
  );
  const hasAnytestOption = Boolean(
    referenceSlotsAvailable
    && refModeControl?.options?.some((o: ImageControlOption) => o.value === "anima_lllite" && o.enabled !== false)
    && refPatchControl?.options?.some((o: ImageControlOption) => o.value === "anima_lllite_v1" && o.enabled !== false)
  );

  const genericReferenceAllowed = referenceSlotsAvailable;
  const supportsReference = genericReferenceAllowed || supportsVibe || hasSnaprefOption || hasAnimaAdapterV2Option || hasAnimarefOption || hasAnytestOption;

  // 解析機能の実可用性
  const supportsTagEstimation = Boolean(taggerAvailable || visionAvailable);

  // 初期選択用途の選定
  const defaultPurpose = useMemo<ImageInputPurpose>(() => {
    if (supportsI2i && !hasExistingBase) return "image-to-image";
    if (supportsReference) return "reference";
    if (supportsInpaint && !hasExistingInpaint) return "inpaint";
    if (supportsTagEstimation) return "tag-estimation";
    return "material";
  }, [supportsI2i, hasExistingBase, supportsReference, supportsInpaint, hasExistingInpaint, supportsTagEstimation]);

  const [selectedPurpose, setSelectedPurpose] = useState<ImageInputPurpose>(defaultPurpose);

  // 初期参照サブタイプの選定
  const defaultRefSubtype = useMemo<ImageReferenceSubtype>(() => {
    const currentMode = generationSettings.reference_mode;
    const currentPatch = generationSettings.reference_patch_id;
    if (currentMode === "anima_ref_adapter_v2" && hasAnimaAdapterV2Option) return "anima_adapter_v2";
    if (["anima_snapref_char", "anima_snapref_v2s"].includes(String(currentMode)) && hasSnaprefOption) return "snapref";
    if (currentPatch === "anima_kawai_inpaint_lllite" && hasAnimarefOption) return "animaref";
    if (currentPatch === "anima_lllite_v1" && hasAnytestOption) return "anytest";
    if (hasSnaprefOption) return "snapref";
    if (hasAnimaAdapterV2Option) return "anima_adapter_v2";
    if (hasAnimarefOption) return "animaref";
    if (supportsVibe && !genericReferenceAllowed) return "vibe";
    return "reference";
  }, [generationSettings.reference_mode, generationSettings.reference_patch_id, hasSnaprefOption, hasAnimaAdapterV2Option, hasAnimarefOption, hasAnytestOption, supportsVibe, genericReferenceAllowed]);

  const [referenceSubtype, setReferenceSubtype] = useState<ImageReferenceSubtype>(defaultRefSubtype);

  // タグ推定エンジンの初期選定
  const defaultTagEngine = useMemo<TagEstimationEngine>(() => {
    if (taggerAvailable) return "tagger";
    if (visionAvailable) return "vision";
    return "tagger";
  }, [taggerAvailable, visionAvailable]);

  const [tagEngine, setTagEngine] = useState<TagEstimationEngine>(defaultTagEngine);
  const [materialCategory, setMaterialCategory] = useState<"character" | "style" | "outfit">("character");

  useEffect(() => {
    if (open) {
      setSelectedPurpose(defaultPurpose);
      setReferenceSubtype(defaultRefSubtype);
      setTagEngine(defaultTagEngine);
      setMaterialCategory("character");
    }
  }, [open, defaultPurpose, defaultRefSubtype, defaultTagEngine]);

  // プレビュー用URLの生成と解放
  const previewUrls = useMemo(() => {
    if (!open || !files.length) return [];
    return files.map((file) => ({
      name: file.name,
      size: file.size,
      type: file.type,
      url: createSafePreviewUrl(file),
    }));
  }, [open, files]);

  useEffect(() => {
    return () => {
      previewUrls.forEach((item) => revokeSafePreviewUrl(item.url));
    };
  }, [previewUrls]);

  const handleApply = () => {
    onApply({
      purpose: selectedPurpose,
      referenceSubtype: selectedPurpose === "reference" ? referenceSubtype : undefined,
      tagEstimationEngine: selectedPurpose === "tag-estimation" ? tagEngine : undefined,
      ...(selectedPurpose === "material" ? { materialCategory } : {}),
    });
  };

  const isSelectedValid = useMemo(() => {
    if (selectedPurpose === "image-to-image") return supportsI2i;
    if (selectedPurpose === "inpaint") return supportsInpaint;
    if (selectedPurpose === "reference") return supportsReference;
    if (selectedPurpose === "tag-estimation") return supportsTagEstimation;
    if (selectedPurpose === "material") return true;
    return false;
  }, [selectedPurpose, supportsI2i, supportsInpaint, supportsReference, supportsTagEstimation]);

  const purposeHelp = (
    <InlineHelp label="投入画像の用途について">
      <p>投入された画像の用途を選択してください。決定するまで既存の入力・設定・プロンプトは変更されません。</p>
      <ul>
        <li><strong>画像から画像へ (i2i)</strong>: 投入画像をベースとして生成します。</li>
        <li><strong>インペイント (部分修正)</strong>: 投入画像の一部を描き直す元画像として設定します。有効なマスクが用意されるまで生成は開始されません。</li>
        <li><strong>タグ・キャプション推定</strong>: プロンプト用のタグや説明文を推定します。生成モデルの参照枠を消費せず、決定時にも解析は自動開始されません。</li>
        <li><strong>参照画像</strong>: SnapRef、Anima Ref Adapter v2、Anima Kawai LLLite、Vibe、通常参照などモデル正本に登録された参照方式へ接続します。</li>
        <li><strong>素材として登録</strong>: 画像を保存し、キャラまたは画風の素材編集画面を開きます。</li>
      </ul>
    </InlineHelp>
  );

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <span>投入画像の用途を選択</span>
          {purposeHelp}
        </div>
      }
      className="image-drop-purpose-dialog"
    >
      <div style={{ display: "grid", gap: "12px", minWidth: 0 }}>
        {/* 投入ファイル一覧 */}
        <div
          style={{
            display: "grid",
            gap: "6px",
            padding: "8px 12px",
            border: "1px solid var(--line-soft)",
            borderRadius: "var(--radius-md, 8px)",
            backgroundColor: "var(--bg-card)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <span style={{ fontSize: "12px", fontWeight: 600, color: "var(--muted)" }}>
              投入画像 ({files.length}件)
            </span>
            <span style={{ fontSize: "11px", color: "var(--dim)" }}>
              対象モデル: <strong style={{ color: "var(--text)" }}>{modelLabel}</strong>
            </span>
          </div>
          <div style={{ display: "flex", gap: "8px", overflowX: "auto", paddingBottom: "2px" }}>
            {previewUrls.map((item, index) => (
              <div
                key={`${item.name}-${index}`}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                  padding: "4px 8px",
                  border: "1px solid var(--line-soft)",
                  borderRadius: "var(--radius-sm, 6px)",
                  backgroundColor: "var(--bg-elevated)",
                  fontSize: "12px",
                  maxWidth: "220px",
                  flexShrink: 0,
                }}
              >
                <img
                  src={item.url}
                  alt={item.name}
                  style={{
                    width: "32px",
                    height: "32px",
                    objectFit: "cover",
                    borderRadius: "4px",
                    border: "1px solid var(--line-soft)",
                  }}
                />
                <div style={{ minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: 500, color: "var(--text)" }}>
                    {item.name}
                  </div>
                  <div style={{ fontSize: "10px", color: "var(--dim)" }}>
                    {formatFileSize(item.size)}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* 用途選択肢カード群 */}
        <div style={{ display: "grid", gap: "8px" }} role="radiogroup" aria-label="画像用途の選択">
          {/* ① i2i (画像から画像へ) */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "8px",
              padding: "10px 12px",
              border: `1px solid ${selectedPurpose === "image-to-image" ? "var(--accent)" : "var(--line)"}`,
              borderRadius: "var(--radius-md, 8px)",
              backgroundColor: selectedPurpose === "image-to-image" ? "color-mix(in srgb, var(--accent) 12%, var(--bg-card))" : "var(--bg-card)",
              cursor: supportsI2i ? "pointer" : "not-allowed",
              opacity: supportsI2i ? 1 : 0.5,
              boxShadow: selectedPurpose === "image-to-image" ? "0 0 0 1px var(--accent)" : "none",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <input
                type="radio"
                name="image-purpose"
                value="image-to-image"
                checked={selectedPurpose === "image-to-image"}
                disabled={!supportsI2i}
                onChange={() => setSelectedPurpose("image-to-image")}
              />
              <StudioIcon name="generate" style={{ width: "16px", height: "16px", color: "var(--accent-strong)" }} />
              <strong style={{ fontSize: "13px", color: "var(--text)" }}>画像から画像へ (i2i)</strong>
            </div>
            {!supportsI2i && (
              <span className="studio-badge danger" style={{ fontSize: "10px", padding: "1px 6px" }}>
                モデル非対応
              </span>
            )}
          </label>

          {/* ② インペイント (部分修正) */}
          <label
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: "8px",
              padding: "10px 12px",
              border: `1px solid ${selectedPurpose === "inpaint" ? "var(--accent)" : "var(--line)"}`,
              borderRadius: "var(--radius-md, 8px)",
              backgroundColor: selectedPurpose === "inpaint" ? "color-mix(in srgb, var(--accent) 12%, var(--bg-card))" : "var(--bg-card)",
              cursor: supportsInpaint ? "pointer" : "not-allowed",
              opacity: supportsInpaint ? 1 : 0.5,
              boxShadow: selectedPurpose === "inpaint" ? "0 0 0 1px var(--accent)" : "none",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              <input
                type="radio"
                name="image-purpose"
                value="inpaint"
                checked={selectedPurpose === "inpaint"}
                disabled={!supportsInpaint}
                onChange={() => setSelectedPurpose("inpaint")}
              />
              <StudioIcon name="inpaint" style={{ width: "16px", height: "16px", color: "var(--accent-strong)" }} />
              <strong style={{ fontSize: "13px", color: "var(--text)" }}>インペイント (部分修正)</strong>
            </div>
            {!supportsInpaint && (
              <span className="studio-badge danger" style={{ fontSize: "10px", padding: "1px 6px" }}>
                モデル非対応
              </span>
            )}
          </label>

          {/* ③ タグ推定 (タグ・キャプション推定) */}
          <div
            style={{
              display: "grid",
              gap: "8px",
              padding: "10px 12px",
              border: `1px solid ${selectedPurpose === "tag-estimation" ? "var(--accent)" : "var(--line)"}`,
              borderRadius: "var(--radius-md, 8px)",
              backgroundColor: selectedPurpose === "tag-estimation" ? "color-mix(in srgb, var(--accent) 12%, var(--bg-card))" : "var(--bg-card)",
              cursor: supportsTagEstimation ? "default" : "not-allowed",
              opacity: supportsTagEstimation ? 1 : 0.5,
              boxShadow: selectedPurpose === "tag-estimation" ? "0 0 0 1px var(--accent)" : "none",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <label style={{ display: "flex", alignItems: "center", gap: "8px", cursor: supportsTagEstimation ? "pointer" : "not-allowed" }}>
                <input
                  type="radio"
                  name="image-purpose"
                  value="tag-estimation"
                  checked={selectedPurpose === "tag-estimation"}
                  disabled={!supportsTagEstimation}
                  onChange={() => setSelectedPurpose("tag-estimation")}
                />
                <StudioIcon name="search" style={{ width: "16px", height: "16px", color: "var(--accent-strong)" }} />
                <strong style={{ fontSize: "13px", color: "var(--text)" }}>タグ・キャプション推定</strong>
              </label>
              {!supportsTagEstimation && (
                <span className="studio-badge danger" style={{ fontSize: "10px", padding: "1px 6px" }}>
                  解析機能未接続
                </span>
              )}
            </div>

            {/* タグ推定の後段オプション */}
            {selectedPurpose === "tag-estimation" && supportsTagEstimation && (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  gap: "12px",
                  marginLeft: "24px",
                  padding: "6px 8px",
                  borderRadius: "var(--radius-sm, 6px)",
                  backgroundColor: "var(--bg-elevated)",
                  border: "1px solid var(--line-soft)",
                }}
              >
                <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--muted)" }}>
                  方式:
                </span>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "12px", cursor: taggerAvailable ? "pointer" : "not-allowed", opacity: taggerAvailable ? 1 : 0.5 }}>
                  <input
                    type="radio"
                    name="tag-engine"
                    value="tagger"
                    checked={tagEngine === "tagger"}
                    disabled={!taggerAvailable}
                    onChange={() => setTagEngine("tagger")}
                  />
                  <span style={{ color: "var(--text)" }}>CL Tagger v2 (タグ候補)</span>
                </label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", fontSize: "12px", cursor: visionAvailable ? "pointer" : "not-allowed", opacity: visionAvailable ? 1 : 0.5 }}>
                  <input
                    type="radio"
                    name="tag-engine"
                    value="vision"
                    checked={tagEngine === "vision"}
                    disabled={!visionAvailable}
                    onChange={() => setTagEngine("vision")}
                  />
                  <span style={{ color: "var(--text)" }}>Vision (MOSS Caption)</span>
                </label>
              </div>
            )}
          </div>

          <div style={{ display: "grid", gap: "8px", padding: "10px 12px", border: `1px solid ${selectedPurpose === "material" ? "var(--accent)" : "var(--line)"}`, borderRadius: "var(--radius-md, 8px)", backgroundColor: selectedPurpose === "material" ? "color-mix(in srgb, var(--accent) 12%, var(--bg-card))" : "var(--bg-card)" }}>
            <label style={{ display: "flex", alignItems: "center", gap: "8px", minHeight: "44px", cursor: "pointer" }}>
              <input type="radio" name="image-purpose" value="material" checked={selectedPurpose === "material"} onChange={() => setSelectedPurpose("material")} />
              <strong>素材として登録</strong>
            </label>
            {selectedPurpose === "material" && (
              <div role="radiogroup" aria-label="素材カテゴリ" style={{ display: "flex", flexWrap: "wrap", gap: "12px", marginLeft: "24px" }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", minHeight: "44px" }}><input type="radio" name="material-category" checked={materialCategory === "character"} onChange={() => setMaterialCategory("character")} />キャラ</label><label style={{ display: "inline-flex", alignItems: "center", gap: "6px", minHeight: "44px" }}><input type="radio" name="material-category" checked={materialCategory === "outfit"} onChange={() => setMaterialCategory("outfit")} />衣装</label>
                <label style={{ display: "inline-flex", alignItems: "center", gap: "6px", minHeight: "44px" }}><input type="radio" name="material-category" checked={materialCategory === "style"} onChange={() => setMaterialCategory("style")} />画風</label>
              </div>
            )}
          </div>

          {/* ④ 参照画像 (キャラクター・スタイル) */}
          <div
            style={{
              display: "grid",
              gap: "8px",
              padding: "10px 12px",
              border: `1px solid ${selectedPurpose === "reference" ? "var(--accent)" : "var(--line)"}`,
              borderRadius: "var(--radius-md, 8px)",
              backgroundColor: selectedPurpose === "reference" ? "color-mix(in srgb, var(--accent) 12%, var(--bg-card))" : "var(--bg-card)",
              cursor: supportsReference ? "default" : "not-allowed",
              opacity: supportsReference ? 1 : 0.5,
              boxShadow: selectedPurpose === "reference" ? "0 0 0 1px var(--accent)" : "none",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
              <label style={{ display: "flex", alignItems: "center", gap: "8px", cursor: supportsReference ? "pointer" : "not-allowed" }}>
                <input
                  type="radio"
                  name="image-purpose"
                  value="reference"
                  checked={selectedPurpose === "reference"}
                  disabled={!supportsReference}
                  onChange={() => setSelectedPurpose("reference")}
                />
                <StudioIcon name="reference" style={{ width: "16px", height: "16px", color: "var(--accent-strong)" }} />
                <strong style={{ fontSize: "13px", color: "var(--text)" }}>参照画像 (キャラクター・スタイル)</strong>
              </label>
              {!supportsReference && (
                <span className="studio-badge danger" style={{ fontSize: "10px", padding: "1px 6px" }}>
                  モデル非対応
                </span>
              )}
            </div>

            {/* 参照方式の後段オプション */}
            {selectedPurpose === "reference" && supportsReference && (
              <div
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  gap: "10px",
                  marginLeft: "24px",
                  padding: "6px 8px",
                  borderRadius: "var(--radius-sm, 6px)",
                  backgroundColor: "var(--bg-elevated)",
                  border: "1px solid var(--line-soft)",
                }}
              >
                <span style={{ fontSize: "11px", fontWeight: 600, color: "var(--muted)" }}>
                  方式:
                </span>
                {hasSnaprefOption && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input
                      type="radio"
                      name="reference-subtype"
                      value="snapref"
                      checked={referenceSubtype === "snapref"}
                      onChange={() => setReferenceSubtype("snapref")}
                    />
                    <span style={{ color: "var(--text)" }}>SnapRef</span>
                  </label>
                )}
                {hasAnimaAdapterV2Option && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input type="radio" name="reference-subtype" value="anima_adapter_v2" checked={referenceSubtype === "anima_adapter_v2"} onChange={() => setReferenceSubtype("anima_adapter_v2")} />
                    <span style={{ color: "var(--text)" }}>Anima Ref Adapter v2</span>
                  </label>
                )}
                {hasAnimarefOption && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input
                      type="radio"
                      name="reference-subtype"
                      value="animaref"
                      checked={referenceSubtype === "animaref"}
                      onChange={() => setReferenceSubtype("animaref")}
                    />
                    <span style={{ color: "var(--text)" }}>Anima Kawai LLLite</span>
                  </label>
                )}
                {hasAnytestOption && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input
                      type="radio"
                      name="reference-subtype"
                      value="anytest"
                      checked={referenceSubtype === "anytest"}
                      onChange={() => setReferenceSubtype("anytest")}
                    />
                    <span style={{ color: "var(--text)" }}>Anytest</span>
                  </label>
                )}
                {supportsVibe && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input
                      type="radio"
                      name="reference-subtype"
                      value="vibe"
                      checked={referenceSubtype === "vibe"}
                      onChange={() => setReferenceSubtype("vibe")}
                    />
                    <span style={{ color: "var(--text)" }}>Vibe</span>
                  </label>
                )}
                {genericReferenceAllowed && (
                  <label style={{ display: "inline-flex", alignItems: "center", gap: "4px", fontSize: "12px", cursor: "pointer" }}>
                    <input
                      type="radio"
                      name="reference-subtype"
                      value="reference"
                      checked={referenceSubtype === "reference"}
                      onChange={() => setReferenceSubtype("reference")}
                    />
                    <span style={{ color: "var(--text)" }}>通常参照</span>
                  </label>
                )}
              </div>
            )}
          </div>
        </div>

        {/* フッター操作ボタン */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "flex-end",
            gap: "10px",
            paddingTop: "8px",
            borderTop: "1px solid var(--line-soft)",
          }}
        >
          <button
            type="button"
            className="secondary-button"
            onClick={onClose}
          >
            {t("image.cancel", "キャンセル")}
          </button>
          <button
            type="button"
            className="primary-button"
            disabled={!isSelectedValid}
            onClick={handleApply}
          >
            この用途で使用する
          </button>
        </div>
      </div>
    </Dialog>
  );
}
