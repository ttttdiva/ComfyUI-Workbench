"""名前付きH3 LoRA組合せのsemantic preset境界。

H3 LoRA組合せは、通常Videoでユーザーが選んだadapterと強度だけを保存する
小さなPresetStore layerである。実行、workflow、ファイルパス、推薦promptはこの
moduleの責務ではない。保存先は既存のscoped PresetStoreであり、revision historyも
PresetStoreに任せる。

保存した組合せを再利用する時は、必ずその時点のserver-owned H3 inventoryを照会
する。消えたadapterを別のadapterへ置換したり、一覧から黙って削除したりしない。
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .domain import ScopeContext
from .image_recommendations import (
    CatalogRecommendationDefinition,
    recommendation_definitions_from_metadata,
)
from .preset import (
    PresetAccessDenied,
    PresetCreate,
    PresetNotFound,
    PresetRevisionConflict,
    PresetValidationError,
)

H3_LORA_COMBO_KIND = "h3_lora_combo"
H3_LORA_COMBO_SCHEMA = "h3-lora-combo/v1"
H3_LORA_COMBO_RECIPE_ORIGIN = "user"
H3_LORA_COMBO_RECIPE_NOTICE = (
    "User-saved H3 LoRA recipe. It is not a trigger or publisher recommendation; "
    "recommended prompts and strengths are not stored."
)
H3_LORA_MAX = 8
H3_LORA_CATALOG_SCHEMA = "h3-nsfw-lora-notes/v1"
H3_LORA_CATALOG_ORIGIN = "配置済み設定・未検証"
H3_LORA_CATALOG_RESOURCE = "data/h3_nsfw_lora_notes.json"
H3_LORA_CATALOG_MAX_BYTES = 2 * 1024 * 1024
H3_LORA_ADAPTER_ID_RE = re.compile(r"^wad_[A-Za-z0-9_-]{8,160}$")
H3_LORA_CANDIDATE_ID_RE = re.compile(r"^h3c_[A-Za-z0-9_-]{8,160}$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class H3LoraPresetError(Exception):
    """Expected failure at the H3 LoRA preset boundary."""

    status_code = 503
    code = "h3_lora_preset_unavailable"


class H3LoraPresetUnavailable(H3LoraPresetError):
    status_code = 503
    code = "h3_lora_preset_unavailable"


class H3LoraPresetValidationError(H3LoraPresetError, ValueError):
    status_code = 422
    code = "h3_lora_preset_invalid"


class H3LoraCatalogUnavailable(H3LoraPresetError):
    status_code = 503
    code = "h3_lora_catalog_unavailable"


class H3LoraCatalogCandidateUnavailable(H3LoraPresetError):
    status_code = 409
    code = "h3_lora_catalog_candidate_unavailable"


class H3LoraInventoryUnavailable(H3LoraPresetError):
    status_code = 503
    code = "h3_lora_inventory_unavailable"


class H3LoraInventoryStale(H3LoraPresetError):
    status_code = 409
    code = "h3_lora_inventory_stale"

    def __init__(self, missing_adapter_ids: Iterable[str]) -> None:
        self.missing_adapter_ids = tuple(dict.fromkeys(str(value) for value in missing_adapter_ids))
        super().__init__("one or more saved H3 LoRAs are missing from the live inventory")


class H3LoraPresetCorrupt(H3LoraPresetError):
    status_code = 503
    code = "h3_lora_preset_corrupt"


def _finite_strength(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError("H3 LoRA strength must be a finite number")
    if isinstance(value, int):
        if value < 0 or value > 2:
            raise ValueError("H3 LoRA strength must be between 0 and 2")
        return float(value)
    if not isinstance(value, float):
        raise TypeError("H3 LoRA strength must be a finite number")
    if not math.isfinite(value) or value < 0 or value > 2:
        raise ValueError("H3 LoRA strength must be a finite number")
    return value


class H3LoraSelection(BaseModel):
    """One opaque H3 adapter and its user-selected strength."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_id: str = Field(pattern=H3_LORA_ADAPTER_ID_RE.pattern)
    strength: float = Field(default=1.0, ge=0, le=2, allow_inf_nan=False)

    @field_validator("strength", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> float:
        # JSON integers are valid numeric strengths, while bools, strings,
        # NaN, and infinity are not.  This keeps the wire contract explicit
        # without relying on pydantic's string coercion. Check integer bounds
        # before converting: Python can parse an arbitrarily large JSON int,
        # while float(huge_int) raises OverflowError.
        return _finite_strength(value)


class H3LoraCombo(BaseModel):
    """The user-owned named combo shape persisted inside a Preset revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    # An empty combo is a valid explicit "clear the H3 LoRA selection" layer.
    # The Video host may still choose to keep its Save button disabled while
    # the current selection is empty.
    loras: tuple[H3LoraSelection, ...] = Field(max_length=H3_LORA_MAX)

    @field_validator("name", "description")
    @classmethod
    def trim_text(cls, value: str) -> str:
        value = value.strip()
        if _CONTROL_RE.search(value):
            raise ValueError("H3 LoRA combo text contains control characters")
        return value

    @field_validator("loras")
    @classmethod
    def unique_adapters(cls, values: tuple[H3LoraSelection, ...]) -> tuple[H3LoraSelection, ...]:
        ids = [item.adapter_id for item in values]
        if len(ids) != len(set(ids)):
            raise ValueError("H3 LoRA selections must not contain duplicates")
        return values


@dataclass(frozen=True)
class H3LoraInventory:
    """A server-owned snapshot of the live H3 adapter IDs."""

    adapter_ids: frozenset[str]
    available: bool = True
    labels: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def missing(self, combo: H3LoraCombo) -> tuple[str, ...]:
        if not self.available:
            return ()
        return tuple(item.adapter_id for item in combo.loras if item.adapter_id not in self.adapter_ids)

    def resolve_filename_hint(self, filename_hint: str) -> tuple[str, ...]:
        """Resolve an exact full basename or stem against live labels."""

        needle = filename_hint.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if not needle:
            return ()
        matches: set[str] = set()
        for adapter_id, labels in self.labels.items():
            if adapter_id not in self.adapter_ids:
                continue
            for raw_label in labels:
                basename = str(raw_label).replace("\\", "/").rsplit("/", 1)[-1]
                stem = basename.rsplit(".", 1)[0] if "." in basename else basename
                if needle in {basename.casefold(), stem.casefold()}:
                    matches.add(adapter_id)
        return tuple(sorted(matches))


class H3LoraInventoryProvider(Protocol):
    def __call__(self) -> Any: ...


class H3LoraCatalogSourceLora(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    filename_hint: str = Field(min_length=1, max_length=200)
    label: str = Field(min_length=1, max_length=200)
    trigger: str = Field(max_length=32_000)
    strength: float = Field(ge=0, le=2, allow_inf_nan=False)
    notes: str = Field(max_length=4_000)

    @field_validator("filename_hint", "label", "trigger", "notes")
    @classmethod
    def safe_text(cls, value: str) -> str:
        if _CONTROL_RE.search(value):
            raise ValueError("H3 LoRA catalog source text is invalid")
        return value.strip()

    @field_validator("strength", mode="before")
    @classmethod
    def finite_strength(cls, value: Any) -> float:
        return _finite_strength(value)

    @field_validator("filename_hint")
    @classmethod
    def filename_is_hint(cls, value: str) -> str:
        if "/" in value or "\\" in value or value in {".", ".."}:
            raise ValueError("H3 LoRA catalog filename hint is invalid")
        return value


class H3LoraCatalogSourceCombination(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=160)
    members: tuple[str, ...] = Field(min_length=1, max_length=H3_LORA_MAX)
    use: str = Field(max_length=500)

    @field_validator("id", "use")
    @classmethod
    def safe_text(cls, value: str) -> str:
        if _CONTROL_RE.search(value):
            raise ValueError("H3 LoRA catalog combination text is invalid")
        return value.strip()

    @field_validator("members")
    @classmethod
    def member_hints(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item.strip() or "/" in item or "\\" in item for item in value):
            raise ValueError("H3 LoRA catalog combination member is invalid")
        if len(value) != len({item.casefold() for item in value}):
            raise ValueError("H3 LoRA catalog combination members must be unique")
        return tuple(item.strip() for item in value)


class H3LoraCatalogSourceTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=160)
    label: str = Field(min_length=1, max_length=200)
    prompt: str = Field(min_length=1, max_length=32_000)

    @field_validator("id", "label", "prompt")
    @classmethod
    def safe_text(cls, value: str) -> str:
        if _CONTROL_RE.search(value):
            raise ValueError("H3 LoRA catalog template text is invalid")
        return value.strip()


class H3LoraCatalogLoraCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(pattern=H3_LORA_CANDIDATE_ID_RE.pattern)
    label: str
    adapter_id: str | None = Field(default=None, pattern=H3_LORA_ADAPTER_ID_RE.pattern)
    strength: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    trigger: str = ""
    notes: str = ""
    status: Literal["available", "candidate_unavailable"]
    reason: str | None = None
    origin: str = H3_LORA_CATALOG_ORIGIN


class H3LoraCatalogMember(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(pattern=H3_LORA_CANDIDATE_ID_RE.pattern)
    adapter_id: str | None = Field(default=None, pattern=H3_LORA_ADAPTER_ID_RE.pattern)
    status: Literal["available", "candidate_unavailable"]
    reason: str | None = None


class H3LoraCatalogCombinationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(pattern=H3_LORA_CANDIDATE_ID_RE.pattern)
    label: str
    use: str = ""
    members: tuple[H3LoraCatalogMember, ...] = ()
    loras: tuple[H3LoraSelection, ...] = ()
    status: Literal["available", "candidate_unavailable"]
    reason: str | None = None
    origin: str = H3_LORA_CATALOG_ORIGIN


class H3LoraCatalogTemplateCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str = Field(pattern=H3_LORA_CANDIDATE_ID_RE.pattern)
    label: str
    prompt: str = ""
    status: Literal["available", "candidate_unavailable"]
    reason: str | None = None


class H3LoraCatalogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: str = Field(default=H3_LORA_CATALOG_SCHEMA, validation_alias="schema", serialization_alias="schema")
    available: bool
    inventory_available: bool
    revision: str | None = None
    origin: str = H3_LORA_CATALOG_ORIGIN
    reason: str | None = None
    loras: tuple[H3LoraCatalogLoraCandidate, ...] = ()
    combinations: tuple[H3LoraCatalogCombinationCandidate, ...] = ()
    templates: tuple[H3LoraCatalogTemplateCandidate, ...] = ()


@dataclass(frozen=True)
class _H3LoraCatalogBundle:
    response: H3LoraCatalogResponse
    recommendations: Mapping[str, CatalogRecommendationDefinition]
    combinations: Mapping[str, H3LoraCombo]


def _catalog_candidate_id(kind: str, revision: str, index: int) -> str:
    digest = hashlib.sha256(f"h3-catalog:{kind}:{revision}:{index}".encode()).hexdigest()[:32]
    return f"h3c_{digest}"


def _catalog_source_value(value: Any) -> tuple[Mapping[str, Any] | None, str | None, str | None]:
    """Read one bounded source payload without exposing its contents in errors."""

    if isinstance(value, (bytes, bytearray)):
        raw_bytes = bytes(value)
        if not raw_bytes or len(raw_bytes) > H3_LORA_CATALOG_MAX_BYTES:
            return None, None, "source_unavailable"
        revision = hashlib.sha256(raw_bytes).hexdigest()
        try:
            parsed = json.loads(raw_bytes.decode("utf-8-sig"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, revision, "source_invalid"
    elif isinstance(value, Mapping):
        try:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError):
            return None, None, "source_invalid"
        if len(encoded) > H3_LORA_CATALOG_MAX_BYTES:
            return None, None, "source_invalid"
        revision = hashlib.sha256(encoded).hexdigest()
        parsed = value
    else:
        return None, None, "source_unavailable"
    if not isinstance(parsed, Mapping) or parsed.get("schema") != H3_LORA_CATALOG_SCHEMA:
        return None, revision, "source_invalid"
    return parsed, revision, None


def _default_h3_lora_catalog_source() -> bytes:
    try:
        return resources.files("generation_studio").joinpath(H3_LORA_CATALOG_RESOURCE).read_bytes()
    except (FileNotFoundError, OSError) as exc:
        raise H3LoraCatalogUnavailable("H3 LoRA catalog source is unavailable") from exc


def _source_list(raw: Mapping[str, Any], key: str) -> list[Any] | None:
    value = raw.get(key)
    if not isinstance(value, list):
        return None
    return value


class H3LoraPresetProjection(BaseModel):
    """Safe API projection of one generic Preset revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str
    revision_id: str
    revision: int = Field(ge=1)
    name: str
    description: str = ""
    loras: tuple[H3LoraSelection, ...]
    stale: bool = False
    missing_adapter_ids: tuple[str, ...] = ()
    inventory_available: bool = True
    recipe_kind: Literal["user_h3_lora_combo"] = "user_h3_lora_combo"
    recipe_notice: str = H3_LORA_COMBO_RECIPE_NOTICE
    created_at: Any | None = None
    checksum: str | None = None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if isinstance(value, Mapping):
        return value
    raise H3LoraPresetCorrupt("H3 LoRA preset revision is not an object")


def _field(value: Mapping[str, Any], snake: str, camel: str | None = None, default: Any = None) -> Any:
    if snake in value:
        return value[snake]
    if camel is not None and camel in value:
        return value[camel]
    return default


def normalize_inventory(value: Any) -> H3LoraInventory:
    """Normalize an injected or Comfy option snapshot without exposing paths."""

    if isinstance(value, H3LoraInventory):
        return value
    if value is None:
        raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    labels: dict[str, set[str]] = {}
    if isinstance(value, Mapping):
        available = value.get("available", True)
        if available is not True:
            return H3LoraInventory(frozenset(), available=False)
        if "adapter_ids" in value:
            value = value["adapter_ids"]
        elif "items" in value:
            value = value["items"]
        else:
            # A mapping keyed by opaque adapter IDs is a useful fixture shape.
            value = [{"adapter_id": key, "label": child} for key, child in value.items()]
    if isinstance(value, (str, bytes)):
        value = (value,)
    if not isinstance(value, Iterable):
        raise H3LoraInventoryUnavailable("H3 LoRA inventory has an invalid shape")
    ids: set[str] = set()
    for item in value:
        candidate: Any = item
        if isinstance(item, BaseModel):
            candidate = getattr(item, "adapter_id", None)
            if candidate is None:
                candidate = item.model_dump(mode="python").get("adapter_id")
            label = getattr(item, "label", None)
        elif isinstance(item, Mapping):
            candidate = item.get("adapter_id", item.get("id"))
            label = item.get("label")
        else:
            candidate = getattr(item, "adapter_id", item)
            label = getattr(item, "label", None)
        if isinstance(candidate, str) and H3_LORA_ADAPTER_ID_RE.fullmatch(candidate):
            ids.add(candidate)
            if isinstance(label, str) and label.strip():
                labels.setdefault(candidate, set()).add(label.strip())
    return H3LoraInventory(
        frozenset(ids),
        available=True,
        labels={key: tuple(sorted(values)) for key, values in labels.items()},
    )


def combo_preset_input(combo: H3LoraCombo, *, metadata_extra: Mapping[str, Any] | None = None) -> PresetCreate:
    """Build the generic PresetStore payload for a user combo.

    The only generation setting is the user-owned ``loras`` array.  In
    particular, no positive/negative prompt or publisher recommendation
    strength is copied into this payload.
    """

    metadata = {
        "kind": H3_LORA_COMBO_KIND,
        "schema_version": H3_LORA_COMBO_SCHEMA,
        "recipe_origin": H3_LORA_COMBO_RECIPE_ORIGIN,
        "recommendation": False,
    }
    if metadata_extra:
        metadata.update(dict(metadata_extra))
    return PresetCreate.model_validate({
        "name": combo.name,
        "description": combo.description,
        "prompt": "",
        "image_settings": {},
        "generation_settings": {
            "loras": [item.model_dump(mode="python") for item in combo.loras],
        },
        "attachments": [],
        "model_id": None,
        "model_family": None,
        "metadata": metadata,
    })


def _combo_from_revision(value: Any) -> tuple[H3LoraCombo, Mapping[str, Any]]:
    raw = _as_mapping(value)
    metadata = _field(raw, "metadata", default={})
    if not isinstance(metadata, Mapping) or metadata.get("kind") != H3_LORA_COMBO_KIND:
        raise H3LoraPresetCorrupt("preset is not an H3 LoRA combo")
    settings = _field(raw, "generation_settings", "generationSettings", default={})
    if not isinstance(settings, Mapping) or not isinstance(settings.get("loras"), Sequence) or isinstance(settings.get("loras"), (str, bytes)):
        raise H3LoraPresetCorrupt("H3 LoRA combo has no loras array")
    try:
        combo = H3LoraCombo.model_validate({
            "name": _field(raw, "name", default=""),
            "description": _field(raw, "description", default=""),
            "loras": settings["loras"],
        })
    except (TypeError, ValueError) as exc:
        raise H3LoraPresetCorrupt("H3 LoRA combo revision is invalid") from exc
    return combo, raw


def project_h3_lora_preset(value: Any, inventory: H3LoraInventory | None = None) -> H3LoraPresetProjection:
    """Project a generic revision while retaining explicit stale state."""

    combo, raw = _combo_from_revision(value)
    missing = inventory.missing(combo) if inventory is not None and inventory.available else ()
    return H3LoraPresetProjection(
        preset_id=str(_field(raw, "preset_id", "presetId", "")),
        revision_id=str(_field(raw, "revision_id", "revisionId", "")),
        revision=int(_field(raw, "revision", default=1)),
        name=combo.name,
        description=combo.description,
        loras=combo.loras,
        stale=bool(missing),
        missing_adapter_ids=missing,
        inventory_available=True if inventory is None else inventory.available,
        created_at=_field(raw, "created_at", "createdAt"),
        checksum=_field(raw, "checksum"),
    )


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _store_call(store: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    method = getattr(store, method_name, None)
    if not callable(method):
        raise H3LoraPresetUnavailable("H3 LoRA PresetStore is unavailable")
    try:
        return await _maybe_await(method(*args, **kwargs))
    except (PresetAccessDenied, PresetNotFound, PresetRevisionConflict, PresetValidationError):
        raise
    except H3LoraPresetError:
        raise
    except Exception as exc:
        raise H3LoraPresetUnavailable("H3 LoRA PresetStore is unavailable") from exc


class H3LoraCatalogService:
    """Parse the checked-in H3 notes and import only live-resolved entries."""

    def __init__(
        self,
        preset_store: Any,
        inventory_provider: H3LoraInventoryProvider | None,
        *,
        source_loader: Callable[[], Any] | None = None,
    ) -> None:
        self.preset_store = preset_store
        self.inventory_provider = inventory_provider
        self.source_loader = source_loader or _default_h3_lora_catalog_source

    async def _inventory_for_catalog(self) -> H3LoraInventory | None:
        if not callable(self.inventory_provider):
            return None
        try:
            return normalize_inventory(await _maybe_await(self.inventory_provider()))
        except (H3LoraPresetError, TypeError, ValueError, OSError, RuntimeError):
            return None

    @staticmethod
    def _unavailable_response(reason: str, revision: str | None = None) -> _H3LoraCatalogBundle:
        return _H3LoraCatalogBundle(
            response=H3LoraCatalogResponse(
                available=False,
                inventory_available=False,
                revision=revision,
                reason=reason,
            ),
            recommendations={},
            combinations={},
        )

    async def _bundle(self) -> _H3LoraCatalogBundle:
        try:
            source = await _maybe_await(self.source_loader())
        except (H3LoraPresetError, TypeError, ValueError, OSError, RuntimeError):
            return self._unavailable_response("source_unavailable")
        raw, revision, source_reason = _catalog_source_value(source)
        if raw is None or revision is None:
            return self._unavailable_response(source_reason or "source_unavailable", revision)
        lora_values = _source_list(raw, "loras")
        combination_values = _source_list(raw, "combinations")
        template_values = _source_list(raw, "templates")
        if lora_values is None or combination_values is None or template_values is None:
            return self._unavailable_response("source_invalid", revision)

        inventory = await self._inventory_for_catalog()
        inventory_available = bool(inventory is not None and inventory.available)
        lora_rows: list[tuple[H3LoraCatalogSourceLora | None, H3LoraCatalogLoraCandidate, CatalogRecommendationDefinition | None]] = []
        source_hint_rows: dict[str, list[int]] = {}
        recommendations: dict[str, CatalogRecommendationDefinition] = {}
        for index, raw_lora in enumerate(lora_values):
            candidate_id = _catalog_candidate_id("lora", revision, index)
            try:
                source_lora = H3LoraCatalogSourceLora.model_validate(raw_lora)
            except (TypeError, ValueError):
                candidate = H3LoraCatalogLoraCandidate(
                    candidate_id=candidate_id,
                    label="Unavailable configured LoRA",
                    status="candidate_unavailable",
                    reason="invalid_source_entry",
                )
                lora_rows.append((None, candidate, None))
                continue
            source_hint_rows.setdefault(source_lora.filename_hint.casefold(), []).append(index)
            reason: str | None = None
            adapter_id: str | None = None
            definition: CatalogRecommendationDefinition | None = None
            if not inventory_available:
                reason = "inventory_unavailable"
            else:
                matches = inventory.resolve_filename_hint(source_lora.filename_hint) if inventory is not None else ()
                if len(matches) == 0:
                    reason = "filename_not_found"
                elif len(matches) > 1:
                    reason = "ambiguous_filename_hint"
                else:
                    adapter_id = matches[0]
                    try:
                        definition = CatalogRecommendationDefinition(
                            resource_kind="lora",
                            resource_id=adapter_id,
                            source_ref=None,
                            revision=revision,
                            settings={"strength": source_lora.strength},
                            positive_prompt=source_lora.trigger,
                            negative_prompt="",
                        )
                        # Re-enter through the common metadata parser so this
                        # import path cannot drift from image recommendations.
                        definition = recommendation_definitions_from_metadata({
                            "catalog_recommendations": [definition.model_dump(mode="json")],
                        })[0]
                    except (TypeError, ValueError):
                        adapter_id = None
                        reason = "recommendation_invalid"
            candidate = H3LoraCatalogLoraCandidate(
                candidate_id=candidate_id,
                label=source_lora.label,
                adapter_id=adapter_id,
                strength=source_lora.strength,
                trigger=source_lora.trigger,
                notes=source_lora.notes,
                status="available" if adapter_id and definition is not None else "candidate_unavailable",
                reason=reason,
            )
            if definition is not None:
                recommendations[candidate_id] = definition
            lora_rows.append((source_lora, candidate, definition))

        combinations: dict[str, H3LoraCombo] = {}
        combination_candidates: list[H3LoraCatalogCombinationCandidate] = []
        for index, raw_combination in enumerate(combination_values):
            candidate_id = _catalog_candidate_id("combination", revision, index)
            try:
                source_combination = H3LoraCatalogSourceCombination.model_validate(raw_combination)
            except (TypeError, ValueError):
                combination_candidates.append(H3LoraCatalogCombinationCandidate(
                    candidate_id=candidate_id,
                    label="Unavailable configured combination",
                    status="candidate_unavailable",
                    reason="invalid_source_entry",
                ))
                continue
            members: list[H3LoraCatalogMember] = []
            selections: list[H3LoraSelection] = []
            unavailable_reason: str | None = None
            for member_index, member_hint in enumerate(source_combination.members):
                source_indexes = source_hint_rows.get(member_hint.casefold(), [])
                member_candidate_id = (
                    lora_rows[source_indexes[0]][1].candidate_id
                    if len(source_indexes) == 1
                    else _catalog_candidate_id(f"member:{index}:{member_index}", revision, member_index)
                )
                if len(source_indexes) != 1:
                    reason = "member_ambiguous" if len(source_indexes) > 1 else "member_missing"
                    unavailable_reason = unavailable_reason or reason
                    members.append(H3LoraCatalogMember(
                        candidate_id=member_candidate_id,
                        status="candidate_unavailable",
                        reason=reason,
                    ))
                    continue
                combo_source_lora, candidate, _definition = lora_rows[source_indexes[0]]
                if combo_source_lora is None or candidate.status != "available" or candidate.adapter_id is None:
                    unavailable_reason = unavailable_reason or candidate.reason or "member_unavailable"
                    members.append(H3LoraCatalogMember(
                        candidate_id=member_candidate_id,
                        adapter_id=candidate.adapter_id,
                        status="candidate_unavailable",
                        reason=candidate.reason or "member_unavailable",
                    ))
                    continue
                members.append(H3LoraCatalogMember(
                    candidate_id=member_candidate_id,
                    adapter_id=candidate.adapter_id,
                    status="available",
                ))
                selections.append(H3LoraSelection(adapter_id=candidate.adapter_id, strength=combo_source_lora.strength))
            combination_candidate = H3LoraCatalogCombinationCandidate(
                candidate_id=candidate_id,
                label=source_combination.id,
                use=source_combination.use,
                members=tuple(members),
                loras=tuple(selections) if unavailable_reason is None else (),
                status="available" if unavailable_reason is None else "candidate_unavailable",
                reason=unavailable_reason,
            )
            combination_candidates.append(combination_candidate)
            if unavailable_reason is None:
                combinations[candidate_id] = H3LoraCombo(
                    name=source_combination.id,
                    description=source_combination.use,
                    loras=tuple(selections),
                )

        templates: list[H3LoraCatalogTemplateCandidate] = []
        for index, raw_template in enumerate(template_values):
            candidate_id = _catalog_candidate_id("template", revision, index)
            try:
                template = H3LoraCatalogSourceTemplate.model_validate(raw_template)
            except (TypeError, ValueError):
                templates.append(H3LoraCatalogTemplateCandidate(
                    candidate_id=candidate_id,
                    label="Unavailable configured template",
                    status="candidate_unavailable",
                    reason="invalid_source_entry",
                ))
            else:
                templates.append(H3LoraCatalogTemplateCandidate(
                    candidate_id=candidate_id,
                    label=template.label,
                    prompt=template.prompt,
                    status="available",
                ))

        source_has_rows = bool(lora_values or combination_values or template_values)
        response = H3LoraCatalogResponse(
            available=source_has_rows,
            inventory_available=inventory_available,
            revision=revision,
            loras=tuple(candidate for _source, candidate, _definition in lora_rows),
            combinations=tuple(combination_candidates),
            templates=tuple(templates),
            reason=None if source_has_rows else "source_empty",
        )
        return _H3LoraCatalogBundle(response, recommendations, combinations)

    async def candidates(self) -> H3LoraCatalogResponse:
        return (await self._bundle()).response

    async def import_recommendation(self, scope: ScopeContext, candidate_id: str) -> dict[str, Any]:
        bundle = await self._bundle()
        definition = bundle.recommendations.get(candidate_id)
        if definition is None:
            raise H3LoraCatalogCandidateUnavailable("H3 LoRA catalog recommendation is unavailable")
        metadata = {
            "kind": "catalog_recommendation",
            "catalog_recommendations": [definition.model_dump(mode="json")],
            "origin": H3_LORA_CATALOG_ORIGIN,
            "source_schema": H3_LORA_CATALOG_SCHEMA,
        }
        stored = await _store_call(self.preset_store, "create", scope, PresetCreate.model_validate({
            "name": next((item.label for item in bundle.response.loras if item.candidate_id == candidate_id), "H3 LoRA recommendation"),
            "description": H3_LORA_CATALOG_ORIGIN,
            "prompt": "",
            "image_settings": {},
            "generation_settings": {},
            "attachments": [],
            "model_id": None,
            "model_family": None,
            "metadata": metadata,
        }))
        row = _as_mapping(stored)
        return {
            "preset_id": _field(row, "preset_id", "presetId", ""),
            "revision_id": _field(row, "revision_id", "revisionId", ""),
            "revision": int(_field(row, "revision", default=1)),
            "checksum": _field(row, "checksum", default=None),
            "candidate_id": candidate_id,
            "resource_id": definition.resource_id,
            "origin": H3_LORA_CATALOG_ORIGIN,
            "recommendation": definition.model_dump(mode="json"),
        }

    async def import_combination(self, scope: ScopeContext, candidate_id: str) -> H3LoraPresetProjection:
        bundle = await self._bundle()
        combo = bundle.combinations.get(candidate_id)
        if combo is None:
            raise H3LoraCatalogCandidateUnavailable("H3 LoRA catalog combination is unavailable")
        inventory = await self._inventory_for_catalog()
        if inventory is None or not inventory.available or inventory.missing(combo):
            raise H3LoraCatalogCandidateUnavailable("H3 LoRA catalog combination is unavailable")
        stored = await _store_call(self.preset_store, "create", scope, combo_preset_input(combo, metadata_extra={
            "recipe_origin": "configured_unverified_import",
            "catalog_source_schema": H3_LORA_CATALOG_SCHEMA,
            "catalog_source_revision": bundle.response.revision,
            "catalog_recommendation_origin": H3_LORA_CATALOG_ORIGIN,
        }))
        return project_h3_lora_preset(stored, inventory)


class H3LoraPresetService:
    """Scoped service over the existing generic PresetStore."""

    def __init__(self, preset_store: Any, inventory_provider: H3LoraInventoryProvider | None) -> None:
        self.preset_store = preset_store
        self.inventory_provider = inventory_provider

    async def _inventory(self) -> H3LoraInventory:
        if not callable(self.inventory_provider):
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
        try:
            return normalize_inventory(await _maybe_await(self.inventory_provider()))
        except H3LoraPresetError:
            raise
        except Exception as exc:
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable") from exc

    async def _inventory_for_read(self) -> H3LoraInventory | None:
        try:
            return await self._inventory()
        except H3LoraInventoryUnavailable:
            return None

    async def save(self, scope: ScopeContext, combo: H3LoraCombo | Mapping[str, Any]) -> H3LoraPresetProjection:
        try:
            typed = combo if isinstance(combo, H3LoraCombo) else H3LoraCombo.model_validate(combo)
        except (TypeError, ValueError) as exc:
            raise H3LoraPresetValidationError("H3 LoRA combo is invalid") from exc
        inventory = await self._inventory()
        if not inventory.available:
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
        missing = inventory.missing(typed)
        if missing:
            raise H3LoraInventoryStale(missing)
        stored = await _store_call(self.preset_store, "create", scope, combo_preset_input(typed))
        return project_h3_lora_preset(stored, inventory)

    async def list_with_status(self, scope: ScopeContext) -> tuple[tuple[H3LoraPresetProjection, ...], bool]:
        result = await _store_call(self.preset_store, "list", scope)
        if isinstance(result, Sequence) and not isinstance(result, (str, bytes, bytearray)):
            values = result
        else:
            raw = _as_mapping(result)
            values = raw.get("items", ())
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            values = ()
        inventory = await self._inventory_for_read()
        rows: list[H3LoraPresetProjection] = []
        for value in values:
            # Ignore unrelated generic presets, while preserving every H3
            # combo even when one of its adapters became stale. A malformed
            # H3 row is an availability error, not a reason to make it
            # disappear from the scoped list.
            candidate = _as_mapping(value)
            metadata = _field(candidate, "metadata", default={})
            if isinstance(metadata, Mapping) and metadata.get("kind") == H3_LORA_COMBO_KIND:
                rows.append(project_h3_lora_preset(value, inventory))
        rows.sort(key=lambda item: (item.name.casefold(), item.preset_id))
        return tuple(rows), bool(inventory is not None and inventory.available)

    async def list(self, scope: ScopeContext) -> tuple[H3LoraPresetProjection, ...]:
        rows, _inventory_available = await self.list_with_status(scope)
        return rows

    async def get(self, scope: ScopeContext, preset_id: str) -> H3LoraPresetProjection:
        value = await _store_call(self.preset_store, "get", scope, preset_id)
        inventory = await self._inventory_for_read()
        return project_h3_lora_preset(value, inventory)

    async def apply(self, scope: ScopeContext, preset_id: str) -> H3LoraPresetProjection:
        value = await _store_call(self.preset_store, "get", scope, preset_id)
        inventory = await self._inventory()
        if not inventory.available:
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
        projection = project_h3_lora_preset(value, inventory)
        if projection.missing_adapter_ids:
            raise H3LoraInventoryStale(projection.missing_adapter_ids)
        return projection


__all__ = [
    "H3_LORA_ADAPTER_ID_RE",
    "H3_LORA_CATALOG_ORIGIN",
    "H3_LORA_CATALOG_SCHEMA",
    "H3_LORA_COMBO_KIND",
    "H3_LORA_COMBO_RECIPE_NOTICE",
    "H3_LORA_COMBO_RECIPE_ORIGIN",
    "H3_LORA_COMBO_SCHEMA",
    "H3_LORA_MAX",
    "H3LoraCatalogCandidateUnavailable",
    "H3LoraCatalogCombinationCandidate",
    "H3LoraCatalogLoraCandidate",
    "H3LoraCatalogMember",
    "H3LoraCatalogResponse",
    "H3LoraCatalogService",
    "H3LoraCatalogSourceCombination",
    "H3LoraCatalogSourceLora",
    "H3LoraCatalogSourceTemplate",
    "H3LoraCatalogTemplateCandidate",
    "H3LoraCatalogUnavailable",
    "H3LoraCombo",
    "H3LoraInventory",
    "H3LoraInventoryProvider",
    "H3LoraInventoryStale",
    "H3LoraInventoryUnavailable",
    "H3LoraPresetCorrupt",
    "H3LoraPresetError",
    "H3LoraPresetProjection",
    "H3LoraPresetService",
    "H3LoraPresetUnavailable",
    "H3LoraPresetValidationError",
    "H3LoraSelection",
    "combo_preset_input",
    "normalize_inventory",
    "project_h3_lora_preset",
]
