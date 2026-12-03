"""作画計画 v2 のページ・コマ編集メタデータを検証する。

座標は元画像やページの実ピクセルと分離した 0..1 の値を正本にする。
このモジュールは参照画像を取得せず、OutputVersion の存在・所有権・
採用を保証しない。既存 Run/Asset/CAS を迂回する保存先も作らない。
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

DRAWING_PLAN_SCHEMA_V2 = "drawing_plan.v2"
DRAWING_PLAN_SCHEMAS = ("drawing_plan.v1", DRAWING_PLAN_SCHEMA_V2)
MIN_CANVAS_DIMENSION = 32
MAX_CANVAS_DIMENSION = 16384
MAX_CANVAS_PIXELS = 64 * 1024 * 1024
GEOMETRY_EPSILON = 1e-9
_OUTPUT_VERSION_ID_RE = re.compile(r"^outv_[A-Za-z0-9_-]{2,160}$")
_FONT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _finite_number(value: Any) -> bool:
    # bool は int の派生型なので、座標として受理しない。
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or math.isfinite(value))
    )


class _LayoutValidator:
    def __init__(self, schema: Any) -> None:
        self.schema = schema
        self.errors: list[dict[str, str]] = []

    def error(self, code: str, message: str, path: str) -> None:
        self.errors.append({"code": code, "message": message, "path": path})

    def object(self, value: Any, path: str, fields: set[str]) -> Mapping[str, Any] | None:
        if not isinstance(value, Mapping):
            self.error("invalid_layout_type", "編集情報はオブジェクトで指定してください", path)
            return None
        for key in value:
            if key not in fields:
                self.error("unknown_layout_field", "未対応の編集フィールドです", f"{path}.{key}")
        return value

    def metadata(self, owner: Mapping[str, Any], key: str, path: str, check: Any) -> None:
        if key not in owner:
            return
        field_path = f"{path}.{key}"
        if self.schema != DRAWING_PLAN_SCHEMA_V2:
            self.error(
                "v2_metadata_requires_v2",
                "ページ・コマ編集情報には drawing_plan.v2 を指定してください",
                field_path,
            )
            return
        check(owner[key], field_path)

    def point(self, value: Any, path: str) -> None:
        point = self.object(value, path, {"x", "y"})
        if point is None:
            return
        for key in ("x", "y"):
            number = point.get(key)
            if not _finite_number(number) or not 0 <= number <= 1:
                self.error("invalid_layout_number", "座標は有限の 0..1 の数値で指定してください", f"{path}.{key}")

    def rect(self, value: Any, path: str, *, frame: bool = False) -> None:
        fields = {"x", "y", "width", "height"}
        if frame:
            fields.add("kind")
        box = self.object(value, path, fields)
        if box is None:
            return
        if frame and box.get("kind") != "rect":
            self.error("invalid_layout_enum", "コマ枠の kind は rect のみ対応しています", f"{path}.kind")
        valid = True
        for key in ("x", "y", "width", "height"):
            number = box.get(key)
            positive = key in ("width", "height")
            if not _finite_number(number) or not (0 < number <= 1 if positive else 0 <= number <= 1):
                self.error(
                    "invalid_layout_number",
                    "幅・高さは有限の 0 より大きい 1 以下、位置は有限の 0..1 の数値で指定してください",
                    f"{path}.{key}",
                )
                valid = False
        if valid and (
            box["x"] + box["width"] > 1 + GEOMETRY_EPSILON
            or box["y"] + box["height"] > 1 + GEOMETRY_EPSILON
        ):
            self.error("invalid_layout_geometry", "矩形が 0..1 の座標範囲をはみ出しています", path)

    def canvas(self, value: Any, path: str) -> None:
        canvas = self.object(value, path, {"width", "height"})
        if canvas is None:
            return
        valid = True
        for key in ("width", "height"):
            dimension = canvas.get(key)
            if (
                not isinstance(dimension, int)
                or isinstance(dimension, bool)
                or not MIN_CANVAS_DIMENSION <= dimension <= MAX_CANVAS_DIMENSION
            ):
                self.error("invalid_layout_canvas", "ページの幅・高さは 32..16384 の整数で指定してください", f"{path}.{key}")
                valid = False
        if valid and canvas["width"] * canvas["height"] > MAX_CANVAS_PIXELS:
            self.error("invalid_layout_canvas", "ページの総画素数が上限を超えています", path)

    def visual(self, value: Any, path: str) -> None:
        visual = self.object(value, path, {"kind", "output_version_id", "crop"})
        if visual is None:
            return
        if visual.get("kind") not in ("output", "page_crop"):
            self.error("invalid_layout_enum", "画像参照の kind は output または page_crop です", f"{path}.kind")
        output_id = visual.get("output_version_id")
        if not isinstance(output_id, str) or not _OUTPUT_VERSION_ID_RE.fullmatch(output_id):
            self.error("invalid_visual_output", "正式な OutputVersion ID を指定してください", f"{path}.output_version_id")
        if "crop" in visual:
            self.rect(visual["crop"], f"{path}.crop")
        elif visual.get("kind") == "page_crop":
            self.error("invalid_layout_geometry", "page_crop には crop が必要です", f"{path}.crop")

    def lettering(self, value: Any, path: str) -> None:
        lettering = self.object(
            value,
            path,
            {"mode", "bounds", "writing_mode", "bubble_shape", "font_id", "font_size"},
        )
        if lettering is None:
            return
        if lettering.get("mode") not in ("overlay", "generated"):
            self.error("invalid_layout_enum", "文字方式は overlay または generated です", f"{path}.mode")
        if "bounds" in lettering:
            self.rect(lettering["bounds"], f"{path}.bounds")
        for key, choices in (
            ("writing_mode", ("vertical-rl", "horizontal-tb")),
            ("bubble_shape", ("ellipse", "rectangle", "none")),
        ):
            if key in lettering and lettering[key] not in choices:
                self.error("invalid_layout_enum", "未対応の文字表示設定です", f"{path}.{key}")
        if "font_id" in lettering:
            font_id = lettering["font_id"]
            if not isinstance(font_id, str) or not _FONT_ID_RE.fullmatch(font_id):
                self.error("invalid_layout_font", "フォントはパスではなく登録 ID で指定してください", f"{path}.font_id")
        if "font_size" in lettering:
            size = lettering["font_size"]
            if not _finite_number(size) or not 0 < size <= MAX_CANVAS_DIMENSION:
                self.error("invalid_layout_font", "文字サイズは有限の 0 より大きい 16384 以下の数値で指定してください", f"{path}.font_size")

    def run(self, plan: Mapping[str, Any]) -> list[dict[str, str]]:
        pages = plan.get("pages")
        if not isinstance(pages, list):
            return self.errors
        for page_index, page in enumerate(pages):
            if not isinstance(page, Mapping):
                continue
            page_path = f"pages[{page_index}]"
            self.metadata(page, "canvas", page_path, self.canvas)
            panels = page.get("panels")
            if not isinstance(panels, list):
                continue
            for panel_index, panel in enumerate(panels):
                if not isinstance(panel, Mapping):
                    continue
                panel_path = f"{page_path}.panels[{panel_index}]"
                self.metadata(panel, "frame", panel_path, lambda value, path: self.rect(value, path, frame=True))
                self.metadata(panel, "visual", panel_path, self.visual)
                for key, field, check in (
                    ("appearances", "position", self.point),
                    ("dialogues", "lettering", self.lettering),
                ):
                    children = panel.get(key)
                    if not isinstance(children, list):
                        continue
                    for index, child in enumerate(children):
                        if isinstance(child, Mapping):
                            self.metadata(child, field, f"{panel_path}.{key}[{index}]", check)
        return self.errors


def validate_normalized_rect(value: Any, path: str = "rect") -> list[dict[str, str]]:
    """生成画像の crop など、種類指定を持たない正規化矩形を検証する。"""
    validator = _LayoutValidator(DRAWING_PLAN_SCHEMA_V2)
    validator.rect(value, path)
    return validator.errors


def validate_drawing_plan_layout(plan: Mapping[str, Any]) -> list[dict[str, str]]:
    """新しい編集情報だけを検証する。既存本文・参照範囲の検証は呼出し元が担う。

    フィールドの省略は保持し、旧計画に矩形や文字方式を推測して補わない。
    v1 に新フィールドを付けた入力は、古いクライアントでの欠落を避けるため拒否する。
    """
    return _LayoutValidator(plan.get("schema", "drawing_plan.v1")).run(plan)
