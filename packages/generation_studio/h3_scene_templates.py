"""H3 Scene Templateの意味層アダプター。

Scene Templateは名前付きでproviderに依存しないPreset revisionです。永続化は
既存Preset storeだけを使い、Runtime Profile、Scene ID、Reference/Asset、
checkpoint、Run、timelineは所有・複製しません。

任意のtrusted bundled sourceの既定pathはリポジトリroot相対の
``data/h3/scene_templates.json``です。暫定schemaは
``{"schema_version": 1, "templates": [{"name": str,
"description": str, "scenes": [{"title": str, "prompt": str,
"frame_count": int, "seed": str}]}]}``とします。schemaとpathは実行計画の
contractが未記入のため暫定で、起動時import・DB seed・同梱データは行いません。
今回のhandoffで配置された ``packages/generation_studio/data/h3_nsfw_lora_notes.json``
は別schema ``h3-nsfw-lora-notes/v1`` の実sourceで、templatesはpromptだけを
持ちます。これは区間構成sourceではないため、候補では「プロンプトのみ・区間
構成未指定」と表示し、明示import時に現在Sceneのframe_count/seedを使って1Sceneへ
投影します。両sourceは内容・pathを混同せず、明示読込時だけ候補として返し、
保存は既存Preset経路を通します。
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field, ValidationError, field_validator, model_validator

from .h3_production import (
    Contract,
    ProductionDraft,
    ProductionError,
    Scene,
    digest,
    require_write,
)
from .preset import (
    PresetAccessDenied,
    PresetCreate,
    PresetError,
    PresetNotFound,
    PresetPatch,
    PresetRevisionConflict,
    PresetValidationError,
)

SCENE_TEMPLATE_TAG = "h3_scene_template"
type SceneTemplateSchemaVersion = Literal[1]
SCENE_TEMPLATE_SCHEMA_VERSION: SceneTemplateSchemaVersion = 1
DEFAULT_BUNDLED_TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "data" / "h3" / "scene_templates.json"
DEFAULT_LORA_NOTES_PATH = Path(__file__).resolve().parent / "data" / "h3_nsfw_lora_notes.json"
MAX_BUNDLED_TEMPLATES = 128
LORA_NOTES_SCHEMA = "h3-nsfw-lora-notes/v1"
_TEMPLATE_IDEMPOTENCY_KEY = "h3_scene_template_save_key"


class SceneTemplateError(ProductionError):
    """H3 Scene Template境界で返す、秘密を含まない想定エラー。"""


class SceneTemplateScene(Contract):
    """Template境界を越えて保存できる4つのauthoring field。"""

    title: str = Field(min_length=1, max_length=160)
    prompt: str = Field(default="", max_length=32000)
    frame_count: int = Field(ge=5, le=3592)
    seed: str = "0"

    @field_validator("title")
    @classmethod
    def trim_title(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_h3_scene_contract(self) -> SceneTemplateScene:
        # Reuse the canonical H3 Scene validators for the frame grid and
        # uint64 seed instead of maintaining a second set of rules here.
        try:
            Scene(
                scene_id="shot_template_validation",
                title=self.title,
                prompt=self.prompt,
                frame_count=self.frame_count,
                seed=self.seed,
            )
        except ValidationError as exc:
            raise ValueError(str(exc)) from exc
        return self


class SceneTemplateSettings(Contract):
    schema_version: SceneTemplateSchemaVersion
    scenes: list[SceneTemplateScene] = Field(min_length=1, max_length=128)


class SceneTemplateCandidate(Contract):
    """明示読込するtrusted bundled sourceのbounded候補。"""

    candidate_id: str = Field(pattern=r"^h3cand_[a-f0-9]{32}$")
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    schema_version: int | str
    scenes: list[SceneTemplateScene] = Field(default_factory=list, max_length=128)
    prompt: str | None = Field(default=None, max_length=32000)
    origin: Literal["scene_templates", "h3_nsfw_lora_notes"] = "scene_templates"
    candidate_type: Literal["scene_template", "prompt_only"] = "scene_template"
    composition_status: Literal["structured", "interval_unspecified"] = "structured"

    @model_validator(mode="after")
    def validate_candidate_shape(self) -> SceneTemplateCandidate:
        if self.candidate_type == "prompt_only":
            if not self.prompt or self.scenes or self.composition_status != "interval_unspecified":
                raise ValueError("prompt-only candidate must not contain composed scenes")
            if self.origin != "h3_nsfw_lora_notes":
                raise ValueError("prompt-only candidate source is invalid")
        elif not self.scenes or self.prompt is not None or self.composition_status != "structured":
            raise ValueError("structured candidate must contain scenes only")
        return self


class SceneTemplateCandidateImportRequest(Contract):
    """Candidateを既存Presetへ取り込む、任意の名前と冪等性キー。"""

    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=500)
    idempotency_key: str = Field(default_factory=lambda: f"h3-template-import-{uuid4().hex}", min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")
    frame_count: int | None = Field(default=None, ge=5, le=3592)
    seed: str | None = None

    @field_validator("name", "description")
    @classmethod
    def trim_optional_text(cls, value: str | None) -> str | None:
        return None if value is None else value.strip()

    @model_validator(mode="after")
    def validate_current_scene_pin(self) -> SceneTemplateCandidateImportRequest:
        if (self.frame_count is None) != (self.seed is None):
            raise ValueError("frame_count and seed must be supplied together")
        if self.seed is not None:
            SceneTemplateScene(title="Candidate", prompt="", frame_count=self.frame_count or 124, seed=self.seed)
        return self


class SceneTemplateSaveRequest(Contract):
    """現在のdraftまたはauthoring専用Scene listからTemplateを保存する要求。"""

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    draft: ProductionDraft | None = None
    scenes: list[SceneTemplateScene] | None = Field(default=None, min_length=1, max_length=128)
    preset_id: str | None = Field(default=None, pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    expected_revision: int | None = Field(default=None, ge=1)
    idempotency_key: str = Field(default_factory=lambda: f"h3-template-{uuid4().hex}", min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")

    @field_validator("name", "description")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def require_scene_source(self) -> SceneTemplateSaveRequest:
        if self.draft is None and self.scenes is None:
            raise ValueError("draft or scenes is required")
        if self.draft is not None and self.scenes is not None:
            raise ValueError("draft and scenes cannot both be supplied")
        if self.preset_id is None and self.expected_revision is not None:
            raise ValueError("expected_revision requires preset_id")
        return self

    def template_scenes(self) -> list[SceneTemplateScene]:
        if self.scenes is not None:
            return [SceneTemplateScene.model_validate(scene.model_dump(mode="json")) for scene in self.scenes]
        assert self.draft is not None
        # Explicitly project away scene_id and references.  The generic
        # ProductionDraft parser still protects the incoming shape, while the
        # template payload can never retain runtime identity or asset refs.
        return [
            SceneTemplateScene.model_validate(
                {
                    "title": scene.title,
                    "prompt": scene.prompt,
                    "frame_count": scene.frame_count,
                    "seed": scene.seed,
                }
            )
            for scene in self.draft.scenes
        ]


class SceneTemplateApplyRequest(Contract):
    """Profileを検証し、生成を起動せず適用するための現在draft。"""

    draft: ProductionDraft


class SceneTemplate(Contract):
    """名前付きH3 Scene Templateの公開projection。"""

    preset_id: str
    revision_id: str
    revision: int = Field(ge=1)
    name: str
    description: str = ""
    schema_version: SceneTemplateSchemaVersion
    scenes: list[SceneTemplateScene] = Field(min_length=1, max_length=128)


class SceneTemplateApplyResult(Contract):
    template: SceneTemplate
    draft: ProductionDraft


def _value(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _preset_error(exc: Exception) -> SceneTemplateError:
    if isinstance(exc, PresetNotFound):
        return SceneTemplateError("scene_template_not_found", "指定したH3 Scene Templateが見つかりません。", 404)
    if isinstance(exc, PresetAccessDenied):
        return SceneTemplateError("write_required", "この操作にはProjectの編集権限が必要です。", 403)
    if isinstance(exc, PresetRevisionConflict):
        return SceneTemplateError("scene_template_revision_conflict", "Templateが別の編集で更新されました。再読込してください。", 409)
    if isinstance(exc, PresetValidationError):
        return SceneTemplateError("scene_template_invalid", "H3 Scene Templateの内容が不正です。", 422)
    if isinstance(exc, ValidationError):
        return SceneTemplateError("scene_template_invalid", "H3 Scene Templateの内容が不正です。", 422)
    if isinstance(exc, PresetError):
        return SceneTemplateError("scene_template_unavailable", "Preset storeを利用できません。", 503)
    return SceneTemplateError("scene_template_unavailable", "Preset storeを利用できません。", 503)


def _as_settings(source: Any) -> SceneTemplateSettings:
    settings = _value(source, "generation_settings", {})
    try:
        return SceneTemplateSettings.model_validate(settings)
    except (ValidationError, TypeError, ValueError) as exc:
        raise SceneTemplateError("scene_template_invalid", "H3 Scene Templateの保存形式を確認できません。", 422) from exc


def _tags(source: Any) -> list[str]:
    metadata = _value(source, "metadata", {})
    raw = metadata.get("tags", ()) if isinstance(metadata, Mapping) else ()
    return [str(tag) for tag in raw] if isinstance(raw, (list, tuple)) else []


def _as_template(source: Any) -> SceneTemplate | None:
    if SCENE_TEMPLATE_TAG not in _tags(source):
        return None
    settings = _as_settings(source)
    try:
        return SceneTemplate(
            preset_id=str(_value(source, "preset_id", "")),
            revision_id=str(_value(source, "revision_id", "")),
            revision=int(_value(source, "revision", 0)),
            name=str(_value(source, "name", "")),
            description=str(_value(source, "description", "")),
            schema_version=settings.schema_version,
            scenes=settings.scenes,
        )
    except (ValidationError, TypeError, ValueError) as exc:
        raise SceneTemplateError("scene_template_invalid", "H3 Scene Templateの保存形式を確認できません。", 422) from exc


async def _call_store(store: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    operation = getattr(store, method, None)
    if not callable(operation):
        raise SceneTemplateError("scene_template_unavailable", "Preset storeを利用できません。", 503)
    try:
        result = operation(*args, **kwargs)
        return await result if inspect.isawaitable(result) else result
    except SceneTemplateError:
        raise
    except Exception as exc:
        raise _preset_error(exc) from exc


class H3SceneTemplateService:
    """既存Preset storeでTemplate CRUDと適用意味を扱うservice。"""

    def __init__(self, preset_store: Any, production_service: Any | None = None):
        self.store = preset_store
        self.production = production_service

    async def list(self, scope: Any) -> list[SceneTemplate]:
        rows = await _call_store(self.store, "list", scope)
        values = _value(rows, "items", rows)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            raise SceneTemplateError("scene_template_invalid", "Preset listの形式を確認できません。", 503)
        result: list[SceneTemplate] = []
        for row in values:
            template = _as_template(row)
            if template is not None:
                result.append(template)
        return sorted(result, key=lambda item: (item.name.casefold(), item.preset_id))

    async def get(self, scope: Any, preset_id: str) -> SceneTemplate:
        row = await _call_store(self.store, "get", scope, preset_id)
        template = _as_template(row)
        if template is None:
            raise SceneTemplateError("scene_template_not_found", "指定したH3 Scene Templateが見つかりません。", 404)
        return template

    async def _existing_by_key(self, scope: Any, key: str) -> SceneTemplate | None:
        # Generic Preset has no template-specific idempotency API.  The key is
        # stored as safe metadata so an uncertain HTTP retry can recover the
        # same named revision without creating another layer.
        rows = await _call_store(self.store, "list", scope)
        values = _value(rows, "items", rows)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
            return None
        for row in values:
            metadata = _value(row, "metadata", {})
            if not isinstance(metadata, Mapping) or metadata.get(_TEMPLATE_IDEMPOTENCY_KEY) != key:
                continue
            return _as_template(row)
        return None

    async def save(self, scope: Any, request: SceneTemplateSaveRequest) -> SceneTemplate:
        require_write(scope)
        scenes = request.template_scenes()
        if not scenes:
            raise SceneTemplateError("scene_required", "Templateには少なくとも1つのSceneが必要です。", 422)
        settings = {"schema_version": SCENE_TEMPLATE_SCHEMA_VERSION, "scenes": [scene.model_dump(mode="json") for scene in scenes]}
        metadata = {"tags": [SCENE_TEMPLATE_TAG], _TEMPLATE_IDEMPOTENCY_KEY: request.idempotency_key}
        if request.preset_id is None:
            existing = await self._existing_by_key(scope, request.idempotency_key)
            if existing is not None:
                return existing
            try:
                create_payload = PresetCreate(
                    name=request.name,
                    description=request.description,
                    prompt="",
                    generation_settings=settings,
                    metadata=metadata,
                )
            except (PresetError, ValidationError, ValueError) as exc:
                raise _preset_error(exc) from exc
            row = await _call_store(self.store, "create", scope, create_payload)
        else:
            current = await _call_store(self.store, "get", scope, request.preset_id)
            current_template = _as_template(current)
            if current_template is None:
                raise SceneTemplateError("scene_template_not_found", "指定したH3 Scene Templateが見つかりません。", 404)
            old_metadata = _value(current, "metadata", {})
            if isinstance(old_metadata, Mapping) and old_metadata.get(_TEMPLATE_IDEMPOTENCY_KEY) == request.idempotency_key:
                return current_template
            if isinstance(old_metadata, Mapping):
                metadata = {**deepcopy(dict(old_metadata)), **metadata}
            expected = request.expected_revision
            if expected is None:
                expected = int(_value(current, "revision", 0))
            try:
                patch_payload = PresetPatch(name=request.name, description=request.description, generation_settings=settings, metadata=metadata)
            except (PresetError, ValidationError, ValueError) as exc:
                raise _preset_error(exc) from exc
            row = await _call_store(self.store, "patch", scope, request.preset_id, patch_payload, expected_revision=expected)
        template = _as_template(row)
        if template is None:
            raise SceneTemplateError("scene_template_invalid", "保存したH3 Scene Templateを確認できません。", 503)
        return template

    def _profile_frame_lengths(self, scope: Any, profile_id: str) -> set[int] | None:
        if not profile_id:
            return None
        profiles = getattr(self.production, "profiles", None)
        getter = getattr(profiles, "get", None)
        if not callable(getter):
            raise SceneTemplateError("profile_unavailable", "現在のRuntime Profileを確認できません。", 503)
        try:
            profile = getter(scope, profile_id)
        except ProductionError as exc:
            raise SceneTemplateError(exc.code, str(exc), exc.status) from exc
        except Exception as exc:
            raise SceneTemplateError("profile_unavailable", "現在のRuntime Profileを確認できません。", 503) from exc
        return {int(value) for value in getattr(profile, "frame_lengths", ())}

    async def apply(self, scope: Any, preset_id: str, request: SceneTemplateApplyRequest) -> SceneTemplateApplyResult:
        template = await self.get(scope, preset_id)
        allowed_lengths = self._profile_frame_lengths(scope, request.draft.profile_id)
        if allowed_lengths is not None:
            unsupported = sorted({scene.frame_count for scene in template.scenes if scene.frame_count not in allowed_lengths})
            if unsupported:
                raise SceneTemplateError("duration_unsupported", "現在のRuntime ProfileではTemplateのScene長を使用できません。", 422)
        # A fresh opaque Scene ID is allocated for every application.  Template
        # data contains no references, and the current draft's profile/title/
        # brief remain the caller's values.
        scenes = [
            Scene(
                scene_id=f"shot_{uuid4().hex}",
                title=scene.title,
                prompt=scene.prompt,
                frame_count=scene.frame_count,
                seed=scene.seed,
            )
            for scene in template.scenes
        ]
        draft = ProductionDraft.model_validate({
            "title": request.draft.title,
            "brief": request.draft.brief,
            "profile_id": request.draft.profile_id,
            "scenes": [scene.model_dump(mode="json") for scene in scenes],
        })
        return SceneTemplateApplyResult(template=template, draft=draft)


def _candidate_from_request(request: SceneTemplateSaveRequest) -> SceneTemplateCandidate:
    scenes = request.template_scenes()
    payload = {
        "name": request.name,
        "description": request.description,
        "schema_version": SCENE_TEMPLATE_SCHEMA_VERSION,
        "scenes": [scene.model_dump(mode="json") for scene in scenes],
    }
    # Apply the same generic Preset safety boundary before a bundled value is
    # projected to the browser.  A trusted source still cannot smuggle paths,
    # provider secrets, raw graphs, or runtime fields into a candidate.
    try:
        PresetCreate(
            name=request.name,
            description=request.description,
            prompt="",
            generation_settings=payload,
            metadata={"tags": [SCENE_TEMPLATE_TAG]},
        )
    except (PresetError, ValidationError, ValueError) as exc:
        raise SceneTemplateError("scene_template_source_invalid", "bundled H3 Scene Templateの形式が不正です。", 422) from exc
    return SceneTemplateCandidate(
        candidate_id=f"h3cand_{digest(payload)[:32]}",
        name=request.name,
        description=request.description,
        schema_version=SCENE_TEMPLATE_SCHEMA_VERSION,
        scenes=scenes,
    )


def load_bundled_templates(path: str | Path | None = None) -> list[SceneTemplateSaveRequest]:
    """任意のtrusted JSON sourceを読む。fileが無ければ意図的に[]を返す。

    このhelper自体はAPIへ候補を自動登録しない。明示読込の呼び出し元には、
    malformed contentを黙って空へfallbackせず、visibleな
    ``scene_template_source_invalid``を返す。
    """

    source = Path(path) if path is not None else DEFAULT_BUNDLED_TEMPLATE_PATH
    if not source.exists():
        return []
    try:
        if source.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("oversized")
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or raw.get("schema_version") != SCENE_TEMPLATE_SCHEMA_VERSION:
            raise ValueError("schema_version")
        values = raw.get("templates")
        if not isinstance(values, list):
            raise TypeError("templates")
        if len(values) > MAX_BUNDLED_TEMPLATES:
            raise ValueError("too many templates")
        result: list[SceneTemplateSaveRequest] = []
        for value in values:
            if not isinstance(value, Mapping):
                raise TypeError("template")
            result.append(SceneTemplateSaveRequest.model_validate({
                "name": value.get("name"),
                "description": value.get("description", ""),
                "scenes": value.get("scenes"),
            }))
        return result
    except (OSError, TypeError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        raise SceneTemplateError("scene_template_source_invalid", "bundled H3 Scene Templateの形式が不正です。", 422) from exc


def load_bundled_candidates(path: str | Path | None = None) -> list[SceneTemplateCandidate]:
    """structured sourceとhandoff prompt sourceを明示読込し、候補へ投影する。"""

    structured = [_candidate_from_request(request) for request in load_bundled_templates(path)]
    return [*structured, *load_lora_note_candidates()]


def load_lora_note_candidates(path: str | Path | None = None) -> list[SceneTemplateCandidate]:
    """handoffのprompt-only JSONを検証し、区間未指定候補として返す。"""

    source = Path(path) if path is not None else DEFAULT_LORA_NOTES_PATH
    if not source.exists():
        return []
    try:
        if source.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("oversized")
        raw = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping) or raw.get("schema") != LORA_NOTES_SCHEMA:
            raise ValueError("schema")
        allowed = {"schema", "description", "loras", "combinations", "templates"}
        if set(raw).difference(allowed):
            raise ValueError("keys")
        for key in ("loras", "combinations"):
            if key in raw and not isinstance(raw[key], list):
                raise TypeError(key)
        values = raw.get("templates")
        if not isinstance(values, list) or len(values) > MAX_BUNDLED_TEMPLATES:
            raise ValueError("templates")
        result: list[SceneTemplateCandidate] = []
        for value in values:
            if not isinstance(value, Mapping) or set(value) != {"id", "label", "prompt"}:
                raise ValueError("template keys")
            item_id, label, prompt = value["id"], value["label"], value["prompt"]
            if not isinstance(item_id, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", item_id):
                raise ValueError("template id")
            if not isinstance(label, str) or not label.strip() or len(label.strip()) > 160:
                raise ValueError("template label")
            if not isinstance(prompt, str) or not prompt or len(prompt) > 32000:
                raise ValueError("template prompt")
            try:
                PresetCreate(name=label.strip(), prompt=prompt, metadata={"tags": [SCENE_TEMPLATE_TAG]})
            except (PresetError, ValidationError, ValueError) as exc:
                raise ValueError("unsafe template prompt") from exc
            payload = {"schema": LORA_NOTES_SCHEMA, "id": item_id, "label": label.strip(), "prompt": prompt}
            result.append(SceneTemplateCandidate(
                candidate_id=f"h3cand_{digest(payload)[:32]}",
                name=label.strip(),
                description="プロンプトのみ・区間構成未指定",
                schema_version=LORA_NOTES_SCHEMA,
                scenes=[],
                prompt=prompt,
                origin="h3_nsfw_lora_notes",
                candidate_type="prompt_only",
                composition_status="interval_unspecified",
            ))
        return result
    except (OSError, TypeError, ValueError, ValidationError, json.JSONDecodeError) as exc:
        raise SceneTemplateError("scene_template_source_invalid", "bundled H3 Scene Templateの形式が不正です。", 422) from exc


def candidate_save_request(candidate: SceneTemplateCandidate, request: SceneTemplateCandidateImportRequest) -> SceneTemplateSaveRequest:
    """Candidateを既存Preset save用のSceneTemplateSaveRequestへ変換する。"""

    if candidate.candidate_type == "prompt_only":
        if request.frame_count is None or request.seed is None:
            raise SceneTemplateError("scene_template_candidate_scene_required", "現在Sceneのframe数とseedを指定してください。", 422)
        scenes = [SceneTemplateScene(title=candidate.name, prompt=candidate.prompt or "", frame_count=request.frame_count, seed=request.seed)]
    else:
        scenes = candidate.scenes
    return SceneTemplateSaveRequest(
        name=request.name or candidate.name,
        description=request.description if request.description is not None else candidate.description,
        scenes=scenes,
        idempotency_key=request.idempotency_key,
    )


__all__ = [
    "DEFAULT_BUNDLED_TEMPLATE_PATH",
    "DEFAULT_LORA_NOTES_PATH",
    "LORA_NOTES_SCHEMA",
    "MAX_BUNDLED_TEMPLATES",
    "SCENE_TEMPLATE_SCHEMA_VERSION",
    "SCENE_TEMPLATE_TAG",
    "H3SceneTemplateService",
    "SceneTemplate",
    "SceneTemplateApplyRequest",
    "SceneTemplateApplyResult",
    "SceneTemplateCandidate",
    "SceneTemplateCandidateImportRequest",
    "SceneTemplateError",
    "SceneTemplateSaveRequest",
    "SceneTemplateScene",
    "SceneTemplateSettings",
    "candidate_save_request",
    "load_bundled_candidates",
    "load_bundled_templates",
    "load_lora_note_candidates",
]
