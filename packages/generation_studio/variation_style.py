"""Variation V2 Style比較の不変契約と副作用を持たない演算。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
import json
import math
import re
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_STYLES = 64
MAX_CELLS = 128
MAX_SEEDS = 8
MAX_SEED = (1 << 63) - 1
DEFAULT_SEED_MAX = (1 << 32) - 1
KEY_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
ID_PATTERN = r"^[A-Za-z][A-Za-z0-9_-]{3,175}$"
SHA_PATTERN = r"^[a-f0-9]{64}$"


class StyleError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


def canonical(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def identity(prefix: str, *parts: Any) -> str:
    return f"{prefix}_{digest(parts)[:40]}"


def seed_value(value: Any) -> int:
    # Decimal strings avoid JavaScript's lossy 53-bit Number transport.
    if isinstance(value, str) and re.fullmatch(r"0|[1-9][0-9]{0,18}", value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= MAX_SEED:
        raise ValueError("Seedは0〜9223372036854775807の整数です。")
    return value


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RevisionPin(Frozen):
    component_id: str = Field(pattern=r"^vpc_[A-Za-z0-9_-]{8,160}$")
    component_revision_id: str = Field(pattern=r"^vpcr_[A-Za-z0-9_-]{8,160}$")


class PresetPin(Frozen):
    preset_id: str = Field(pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    revision: int = Field(strict=True, ge=1)
    checksum: str = Field(pattern=SHA_PATTERN)


class StyleReference(Frozen):
    asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=SHA_PATTERN)
    role: Literal["vibe", "style"] = "vibe"
    strength: float = Field(default=0.6, ge=0.01, le=1)
    information_extracted: float = Field(default=1, ge=0.01, le=1)

    @field_validator("strength", "information_extracted", mode="before")
    @classmethod
    def finite(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("Style Referenceの強度は有限数です。")
        return float(v)


class StyleLora(Frozen):
    # Runtime filenames are never accepted in a Style or browser request.
    adapter_id: str = Field(pattern=r"^ila_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=SHA_PATTERN)
    strength_model: float = Field(default=1, ge=-2, le=2)
    strength_clip: float = Field(default=1, ge=-2, le=2)

    @field_validator("strength_model", "strength_clip", mode="before")
    @classmethod
    def finite(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("LoRAの強度は有限数です。")
        return float(v)


class StyleBinding(Frozen):
    version: Literal["style-binding.v1"] = "style-binding.v1"
    preset: PresetPin | None = None
    image_model_selection_id: str | None = Field(default=None, pattern=r"^(ims|imd|ien)_[A-Za-z0-9_-]{8,160}$")
    references: tuple[StyleReference, ...] = Field(default=(), max_length=16)
    loras: tuple[StyleLora, ...] = Field(default=(), max_length=4)

    @model_validator(mode="after")
    def unique(self) -> StyleBinding:
        for items, key in ((self.references, "asset_id"), (self.loras, "adapter_id")):
            values = [getattr(item, key) for item in items]
            if len(values) != len(set(values)):
                raise ValueError("Style resourceの参照が重複しています。")
        return self

    @property
    def executable(self) -> bool:
        return bool(self.preset or self.image_model_selection_id or self.references or self.loras)


class StyleComparisonCreate(Frozen):
    source_preview_id: str = Field(pattern=r"^vpre_[A-Za-z0-9_-]{8,160}$")
    source_combination_id: str = Field(pattern=r"^vcom_[A-Za-z0-9_-]{8,160}$")
    styles: tuple[RevisionPin, ...] = Field(min_length=1, max_length=MAX_STYLES)
    image_seeds: tuple[str, ...] = Field(default=(), max_length=MAX_SEEDS)
    comparison_mode: Literal["same_model", "recipe"] = "same_model"
    preservation: Literal["prompt", "reference"] = "prompt"
    idempotency_key: str = Field(pattern=KEY_PATTERN)

    @field_validator("image_seeds", mode="before")
    @classmethod
    def seeds(cls, values: Any) -> tuple[str, ...]:
        if not isinstance(values, (tuple, list)):
            raise ValueError("image_seedsは整数文字列の配列です。")
        return tuple(str(seed_value(v)) for v in values)

    @model_validator(mode="after")
    def bounded_unique(self) -> StyleComparisonCreate:
        keys = [(x.component_id, x.component_revision_id) for x in self.styles]
        if len(set(keys)) != len(keys) or len(set(self.image_seeds)) != len(self.image_seeds):
            raise ValueError("StyleまたはSeedが重複しています。")
        if len(keys) * max(1, len(self.image_seeds)) > MAX_CELLS:
            raise ValueError(f"比較は最大{MAX_CELLS}セルです。")
        return self


class StyleSubmit(Frozen):
    cell_ids: tuple[str, ...] = Field(min_length=1, max_length=MAX_CELLS)
    action: Literal["generate", "same_seed", "new_seed", "resume"] = "generate"
    expected_attempt_id: str | None = Field(default=None, pattern=ID_PATTERN)
    # Consent belongs to this operation. Presets cannot supply it.
    accept_metered_generation: bool = Field(default=False, strict=True)
    idempotency_key: str = Field(pattern=KEY_PATTERN)

    @model_validator(mode="after")
    def valid_action(self) -> StyleSubmit:
        if len(self.cell_ids) != len(set(self.cell_ids)):
            raise ValueError("cell_idsが重複しています。")
        if any(not re.fullmatch(r"vscel_[A-Za-z0-9_-]{8,160}", x) for x in self.cell_ids):
            raise ValueError("cell_idが不正です。")
        if self.action in {"same_seed", "new_seed"} and (len(self.cell_ids) != 1 or not self.expected_attempt_id):
            raise ValueError("個別再生成には対象1件とexpected_attempt_idが必要です。")
        if self.action in {"generate", "resume"} and self.expected_attempt_id is not None:
            raise ValueError("初回生成/再開にはexpected_attempt_idを指定しません。")
        return self


class StyleLineage(Frozen):
    version: Literal["style-comparison.v1"] = "style-comparison.v1"
    comparison_id: str = Field(pattern=r"^vsc_[A-Za-z0-9_-]{8,160}$")
    cell_id: str = Field(pattern=r"^vscel_[A-Za-z0-9_-]{8,160}$")
    attempt_id: str = Field(pattern=r"^vsatt_[A-Za-z0-9_-]{8,160}$")
    fixed_snapshot_checksum: str = Field(pattern=SHA_PATTERN)
    style_component_id: str = Field(pattern=r"^vpc_[A-Za-z0-9_-]{8,160}$")
    style_revision_id: str = Field(pattern=r"^vpcr_[A-Za-z0-9_-]{8,160}$")
    style_checksum: str = Field(pattern=SHA_PATTERN)
    image_seed: str
    original_image_seed: str
    canonical_request_checksum: str = Field(pattern=SHA_PATTERN)

    @field_validator("image_seed", "original_image_seed", mode="before")
    @classmethod
    def seeds(cls, value: Any) -> str:
        return str(seed_value(value))


def validate_style_execution(request: Mapping[str, Any], lineage: Mapping[str, Any]) -> None:
    """保存済みRunのStyle来歴と実入力をworker境界で照合する。"""
    raw = lineage.get("style_comparison")
    if raw is None:
        return
    style = StyleLineage.model_validate(raw)
    expected = seed_value(style.image_seed)
    settings = request.get("generation_settings")
    selection = request.get("image_selection")
    if not isinstance(settings, Mapping) or not isinstance(selection, Mapping):
        raise ValueError("Style canonical image settings must be objects")  # noqa: TRY004
    selection_settings = selection.get("settings")
    if not isinstance(selection_settings, Mapping):
        raise ValueError("Style canonical selection settings must be an object")  # noqa: TRY004
    values = (
        request.get("seed"),
        settings.get("seed"),
        selection_settings.get("seed"),
    )
    if any(seed_value(value) != expected for value in values):
        raise ValueError("Style lineage and canonical image seeds disagree")
    canonical_request = {key: value for key, value in request.items() if key != "variation_lineage"}
    if digest(canonical_request) != style.canonical_request_checksum:
        raise ValueError("Style canonical request checksum disagrees")
    members = [member for member in lineage.get("members", []) if member.get("role_id") == "style"]
    if len(members) != 1 or any((
        members[0].get("component_id") != style.style_component_id,
        members[0].get("component_revision_id") != style.style_revision_id,
        members[0].get("component_checksum") != style.style_checksum,
    )):
        raise ValueError("Style lineage and selected component disagree")


def comparison_seeds(request: StyleComparisonCreate, comparison_id: str) -> tuple[int, ...]:
    return tuple(seed_value(x) for x in request.image_seeds) or (
        int(digest([comparison_id, "image-seed"])[:8], 16),
    )


def next_seed(attempt_id: str, previous: int, maximum: int = DEFAULT_SEED_MAX) -> int:
    maximum = seed_value(maximum)
    if maximum < 1:
        raise StyleError("style_seed_range", "別Seedを選択できないSeed範囲です。")
    candidate = int(digest([attempt_id, "image-seed"])[:16], 16) % (maximum + 1)
    return (candidate + 1) % (maximum + 1) if candidate == previous else candidate


def set_image_seed(request: dict[str, Any], seed: int) -> dict[str, Any]:
    """Update every canonical representation read by the existing worker."""
    seed = seed_value(seed)
    result = deepcopy(request)
    result["seed"] = seed
    result.setdefault("generation_settings", {})["seed"] = seed
    if isinstance(result.get("image_selection"), dict):
        result["image_selection"].setdefault("settings", {})["seed"] = seed
    # A stale nested seed must never override the new top-level seed.
    return result


def synchronize_prompt(request: dict[str, Any], positive: str, negative: str) -> dict[str, Any]:
    result = deepcopy(request)
    result["prompt"], result["negative_prompt"] = positive, negative
    for settings in (result.setdefault("generation_settings", {}),
                     result.setdefault("image_selection", {}).setdefault("settings", {})):
        for alias in ("positive", "positive_prompt", "prompt", "negative", "negative_prompt"):
            settings.pop(alias, None)
        settings["negative_prompt"] = negative
    return result


def fixed_snapshot(source: dict[str, Any], canonical_request: dict[str, Any]) -> dict[str, Any]:
    """Freeze resolved atoms/choices, not just selected component identities."""
    if any(x.get("role_id") == "style" for x in source.get("members", [])):
        raise StyleError("style_base_already_styled", "共通条件のStyleをOffにしてPreviewしてください。")
    snapshot = deepcopy({"combination": source, "canonical_request": canonical_request})
    snapshot["checksum"] = digest(snapshot)
    return snapshot


def check_fixed(snapshot: dict[str, Any]) -> None:
    if snapshot.get("checksum") != digest({k: v for k, v in snapshot.items() if k != "checksum"}):
        raise StyleError("style_snapshot_corrupt", "固定条件のchecksumが一致しません。", 409)


def protected_projection(request: dict[str, Any]) -> dict[str, Any]:
    """Recipe overlays may not change scene/identity/geometry controls."""
    semantics = deepcopy(request.get("image_semantics", {}))
    semantics.pop("vibes", None)
    settings = request.get("generation_settings", {})
    return {
        "image_semantics": semantics,
        "input_asset_ids": deepcopy(request.get("input_asset_ids", [])),
        "attachment_roles": deepcopy(request.get("attachment_roles", {})),
        "size": {k: request.get(k) for k in ("width", "height", "size_preset_id", "aspect_ratio")},
        "geometry_settings": {k: settings.get(k) for k in ("width", "height", "denoise", "reference_mode", "reference_patch_id", "reference_strength", "reference_start_percent", "reference_end_percent")},
    }


STYLE_SETTINGS = frozenset({"steps", "cfg", "sampler_name", "scheduler", "guidance", "quality"})


def apply_preset_settings(semantic: dict[str, Any], preset: dict[str, Any], mode: str) -> dict[str, Any]:
    """A Style preset is a narrow render-settings layer, never a scene preset."""
    if preset.get("prompt") not in (None, "", {}):
        raise StyleError("style_preset_prompt_conflict", "画風PromptはStyle Componentに保存してください。")
    if preset.get("attachments") or preset.get("image_settings"):
        raise StyleError("style_preset_fixed_conflict", "Style Presetは構図/添付/解像度を変更できません。")
    settings = preset.get("generation_settings", {})
    if not isinstance(settings, dict) or set(settings) - STYLE_SETTINGS:
        raise StyleError("style_preset_settings_conflict", "Style Presetに許可されない設定があります。")
    model = preset.get("model_id")
    if model and not re.fullmatch(r"^(ims|imd|ien)_[A-Za-z0-9_-]{8,160}$", model):
        raise StyleError("style_model_not_selection", "Style Presetは具体的なImage Catalog selectionを参照してください。")
    current = semantic.get("image_model_selection_id")
    if mode == "same_model" and model and model != current:
        raise StyleError("style_model_conflict", "同一Model比較ではModelを変更できません。")
    if mode == "same_model" and any(semantic.get("generation_settings", {}).get(k) != v for k, v in settings.items()):
        raise StyleError("style_settings_conflict", "同一条件比較ではSampler等の共通設定を変更できません。recipe比較を使用してください。")
    result = deepcopy(semantic)
    result["generation_settings"] = {**result.get("generation_settings", {}), **settings}
    if model:
        result["image_model_selection_id"] = model
    return result



def assert_common_geometry(base: dict[str, Any], actual: dict[str, Any]) -> None:
    """A different model is not permission to silently change dimensions."""
    def value(request: dict[str, Any], key: str) -> Any:
        if request.get(key) is not None:
            return request[key]
        for settings in (request.get("image_selection", {}).get("settings", {}), request.get("generation_settings", {})):
            if settings.get(key) is not None:
                return settings[key]
        return None
    for key in ("width", "height", "aspect_ratio"):
        expected = value(base, key)
        if expected is not None and value(actual, key) != expected:
            raise StyleError("style_geometry_changed", "Styleの適用で共通画像寸法/比率が変わります。このModelは同じ条件で比較できません。")


def execution_fingerprint(request: dict[str, Any]) -> str:
    # Compare complete canonical requests, excluding only operation-scoped
    # consent and source-owner bookkeeping. No model/default fallback allowed.
    value = deepcopy(request)
    for key in ("accept_metered_generation", "metered", "creation_artifact_pin", "prompt_pin", "preset_lineage", "preset_ids", "prompt_fragments", "prompt_fragment_provenance", "shared_character_pins"):
        value.pop(key, None)
    for settings in (value.get("generation_settings", {}), value.get("image_selection", {}).get("settings", {})):
        settings.pop("accept_metered_generation", None)
        settings.pop("metered", None)
    return digest(value)


def assert_seed_supported(prepared: dict[str, Any], seed: int) -> None:
    # These are Workbench execution contracts, not guesses from model labels.
    executor, provider = prepared.get("executor_kind"), prepared.get("provider_id")
    if executor == "comfy":
        maximum = MAX_SEED
    elif executor == "remote_image" and provider == "qwen_image21_local":
        # 既存local driverは0 <= seed < 2**63を検証し、CPU Generatorへ渡す。
        # provider IDを限定し、seed未対応のbrowser/cloudへ許可を広げない。
        maximum = MAX_SEED
    elif executor == "remote_image" and provider == "novelai":
        maximum = DEFAULT_SEED_MAX
    else:
        raise StyleError("style_seed_unsupported", "この実行経路は同一Seed比較に対応していません。")
    if not 0 <= seed_value(seed) <= maximum:
        raise StyleError("style_seed_range", f"この実行経路のSeed上限は{maximum}です。")


def public_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Allowlist projection; canonical request snapshots never leave the API."""
    return {
        k: deepcopy(plan[k]) for k in (
            "comparison_id", "source_preview_id", "source_combination_id", "derived_preview_id",
            "fixed_snapshot_checksum", "comparison_mode", "preservation", "image_seeds", "checksum",
            "created_at", "warnings",
        ) if k in plan
    } | {"cells": [{k: deepcopy(cell[k]) for k in (
        "cell_id", "ordinal", "style_label", "style_component_id", "style_revision_id",
        "style_checksum", "style_index", "seed_index", "image_seed", "combination_id",
        "mechanisms", "model_selection_id", "model_label", "positive_prompt", "negative_prompt", "requires_metered_confirmation",
    ) if k in cell} for cell in plan["cells"]]}


class StyleProgramEnable(Frozen):
    source_program_revision_id: str = Field(pattern=r"^vpgr_[A-Za-z0-9_-]{8,160}$")


def style_program_definition(base: dict[str, Any]) -> dict[str, Any]:
    """Clone a program definition; never mutate any existing revision."""
    fields = ("label", "program_kind", "stages", "required_role_ids", "max_party_size", "compiler_version")
    result = {key: deepcopy(base[key]) for key in fields if key in base}
    stages = result.get("stages", [])
    if not isinstance(stages, list) or len(stages) >= 64:
        raise StyleError("style_program_limit", "Style stageを追加できません。")
    if any(s.get("role_id") == "style" for s in stages):
        return result
    if any(s.get("stage_id") == "style" for s in stages):
        raise StyleError("style_stage_conflict", "style stage名が別roleに使用されています。")
    result["label"] = str(result.get("label", "Variation"))[:145] + " + Style"
    order = max((s.get("render_order", 0) for s in stages), default=0)
    stages.append({"stage_id": "style", "role_id": "style", "kind": "select_optional",
                   "required": False, "render_order": min(10000, order + 1)})
    return result
