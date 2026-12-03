"""生成画像の保存形式に関する依存のないtyped contract。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ImageSaveSettings(BaseModel):
    """Provider入力から独立した生成画像の出力形式指定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["png", "jpeg", "webp"]
    quality: int = Field(default=90, strict=True, ge=1, le=100)
    jpeg_background: str = Field(default="#ffffff", pattern=r"^#[0-9A-Fa-f]{6}$")

    @model_validator(mode="before")
    @classmethod
    def webp_default_quality(cls, value: Any) -> Any:
        """Use the balanced WebP profile only when quality was not supplied."""

        if isinstance(value, Mapping) and value.get("format") == "webp" and "quality" not in value:
            return {**value, "quality": 85}
        return value


__all__ = ["ImageSaveSettings"]
