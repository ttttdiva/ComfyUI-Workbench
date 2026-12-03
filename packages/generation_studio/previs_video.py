"""プレビズ制作の型・承認・既存Runへの接続。実行/秘密値はworkerが所有する。"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import secrets
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from generation_studio.domain import ScopeViolation
from generation_studio.security import reject_prompt_source, reject_secret_or_path
from pydantic import BaseModel, ConfigDict, Field, model_validator

FAL_PROVIDER_ID = "fal"
FAL_MODEL_ID = "minimax/h3-max-turbo/text-to-video"
COMFY_PROVIDER_ID = "comfy"
COMFY_MODEL_ID = "byteplus/dreamina-seedance-2-0-260128"
VDA_SOURCE_REVISION = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
VDA_WEIGHTS_REVISION = "256875362cff76724b920335dfb4b29dd611f66e"
VDA_WEIGHTS_SHA256 = "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"
FACELESS_PRESET = "Live-action previs with realistic human body, movement and environment. The head is a simple smooth featureless sphere, with no facial features."
TERMINAL = {"succeeded", "failed", "cancelled", "quarantined"}
RECOVERABLE_RESULT_CODES = {
    "previs_result_download_failed",
    "previs_result_ingest_failed",
}
AGENT_LABELS = {
    "codex": "Codex",
    "claude_code": "Claude Code",
    "grok_bot": "Grok Bot",
}


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(18)}"


def _json(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return copy.deepcopy(value)


def _reject_prompt_sources(value: Any, field: str) -> None:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_prompt_sources(child, f"{field}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _reject_prompt_sources(child, f"{field}[{index}]")
    elif isinstance(value, str):
        reject_prompt_source(value, field)


def _get(value: Any, name: str, default: Any = None) -> Any:
    return (
        value.get(name, default)
        if isinstance(value, Mapping)
        else getattr(value, name, default)
    )


async def _await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class PrevisVideoError(ValueError):
    def __init__(self, code: str, status_code: int = 422):
        self.code, self.status_code = code, status_code
        super().__init__(code)


def _require(condition: Any, code: str, status: int = 422) -> None:
    if not condition:
        raise PrevisVideoError(code, status)


def _scope(scope: Any, *, write: bool = False) -> tuple[str, str]:
    workspace, project = _get(scope, "workspace_id"), _get(scope, "project_id")
    _require(
        isinstance(workspace, str) and isinstance(project, str),
        "previs_project_scope_required",
        403,
    )
    if write:
        role = str(_get(scope, "role", ""))
        can_write = getattr(scope, "can_write", None)
        _require(
            (callable(can_write) and can_write())
            or role in {"owner", "admin", "editor", "worker"},
            "previs_write_scope_required",
            403,
        )
    return workspace, project


class AssetPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source_type: Literal["asset", "output_version"]
    source_id: str = Field(pattern=r"^(?:ast|outv)_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    asset_id: str | None = Field(default=None, pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    mime_type: str | None = None
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    duration_ms: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def identity(self):
        _require(
            self.source_id.startswith(
                "ast_" if self.source_type == "asset" else "outv_"
            ),
            "previs_source_type_mismatch",
        )
        if self.source_type == "asset" and self.asset_id is not None:
            _require(self.asset_id == self.source_id, "previs_asset_identity_mismatch")
        return self


class PrevisSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    duration: float = Field(default=5, ge=0.92, le=15, strict=True)
    resolution: Literal["480P", "768P", "1080P"] = "480P"
    aspect_ratio: Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"] = "16:9"
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    prompt_expansion_mode: Literal["disabled", "balanced", "quality"] = "disabled"
    faceless_preset: bool = False


class FinalSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    duration: int = Field(default=5, ge=4, le=15, strict=True)
    resolution: Literal["480p", "720p"] = "720p"
    aspect_ratio: Literal["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"] = (
        "16:9"
    )
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1, strict=True)
    audio_policy: Literal["mute", "generated", "source"] = "mute"


class DepthSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    input_size: int = Field(default=518, ge=196, le=1036, multiple_of=14, strict=True)
    fp32: bool = False
    invert: bool = False
    normalization: Literal["whole_clip_minmax"] = "whole_clip_minmax"
    timing_policy: Literal["native_cfr_reject_vfr"] = "native_cfr_reject_vfr"
    reference_fit: Literal["seedance_reference", "native"] = "seedance_reference"
    start_ms: Literal[0] = 0
    end_ms: None = None

    @model_validator(mode="after")
    def interval(self):
        _require(
            self.end_ms is None or self.end_ms > self.start_ms,
            "previs_interval_invalid",
        )
        return self


def canonical_depth_settings(settings: Any = None) -> dict[str, Any]:
    return {
        **DepthSettings.model_validate(settings or {}).model_dump(mode="json"),
        "model_id": "depth-anything/Video-Depth-Anything-Small",
        "source_revision": VDA_SOURCE_REVISION,
        "weights_revision": VDA_WEIGHTS_REVISION,
        "weights_sha256": VDA_WEIGHTS_SHA256,
        "runner_contract_version": 1,
    }


class CostQuote(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    quote_id: str = Field(default_factory=lambda: new_id("pvq"))
    provider_id: str
    model_id: str
    currency: str = Field(min_length=1, max_length=32)
    estimated_cost_micros: int | None = Field(default=None, ge=0, strict=True)
    maximum_cost_micros: int | None = Field(default=None, ge=0, strict=True)
    actual_cost_micros: int | None = Field(default=None, ge=0, strict=True)
    source: str = Field(min_length=1, max_length=300)
    quoted_at: str = Field(default_factory=now_iso)
    expires_at: str

    @model_validator(mode="after")
    def validate_quote(self):
        for value in (self.quoted_at, self.expires_at):
            parsed = datetime.fromisoformat(value)
            _require(parsed.tzinfo is not None, "previs_quote_timezone_required")
        _require(
            datetime.fromisoformat(self.expires_at)
            > datetime.fromisoformat(self.quoted_at),
            "previs_quote_expiry_invalid",
        )
        if (
            self.maximum_cost_micros is not None
            and self.estimated_cost_micros is not None
        ):
            _require(
                self.maximum_cost_micros >= self.estimated_cost_micros,
                "previs_quote_bound_invalid",
            )
        return self


class SessionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="プレビズからアニメ化", min_length=1, max_length=160)
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )


class SessionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1)
    title: str | None = Field(default=None, min_length=1, max_length=160)
    direction_prompt: str | None = Field(default=None, max_length=50000)
    finish_prompt: str | None = Field(default=None, max_length=20000)
    source: AssetPin | None = None
    character: AssetPin | None = None
    previs_settings: PrevisSettings | None = None
    depth_settings: DepthSettings | None = None
    final_settings: FinalSettings | None = None


class StageAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1)
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )


class AgentTimingCue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    start_ms: int = Field(ge=0, le=120_000, strict=True)
    end_ms: int = Field(gt=0, le=120_000, strict=True)
    description: str = Field(min_length=1, max_length=2_000)

    @model_validator(mode="after")
    def ordered(self):
        _require(self.end_ms > self.start_ms, "previs_agent_timing_invalid")
        reject_secret_or_path(self.description, "previs.agent_timing.description")
        reject_prompt_source(self.description, "previs.agent_timing.description")
        return self


class AgentWorkOrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1, strict=True)
    agent: Literal["codex", "claude_code", "grok_bot"]
    parent_stage_id: str | None = Field(
        default=None, pattern=r"^pvs_[A-Za-z0-9_-]{8,160}$"
    )


class AgentCandidateImport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(ge=1, strict=True)
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )
    agent: Literal["codex", "claude_code", "grok_bot"]
    source_revision: int = Field(ge=1, strict=True)
    work_order_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    parent_stage_id: str | None = Field(
        default=None, pattern=r"^pvs_[A-Za-z0-9_-]{8,160}$"
    )
    output: AssetPin
    duration_ms: int = Field(ge=1, le=120_000, strict=True)
    duration_basis: Literal["browser_media_metadata"]
    fps: float = Field(gt=0, le=240, strict=True, allow_inf_nan=False)
    camera_timing: tuple[AgentTimingCue, ...] = Field(min_length=1, max_length=64)
    action_timing: tuple[AgentTimingCue, ...] = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def valid_import(self):
        _require(
            self.output.source_type == "asset"
            and self.output.asset_id in {None, self.output.source_id},
            "previs_agent_uploaded_asset_required",
        )
        for cue in (*self.camera_timing, *self.action_timing):
            _require(
                cue.end_ms <= self.duration_ms, "previs_agent_timing_out_of_range"
            )
        return self


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )
    expected_request_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    external_egress_approved: Literal[True]
    billing_approved: Literal[True]
    max_cost_micros: int = Field(gt=0, strict=True)
    currency: str = Field(min_length=1, max_length=32)
    quote_id: str = Field(min_length=1, max_length=160)


class EgressApprovalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )
    expected_request_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    external_egress_approved: Literal[True]


class AdoptRequest(StageAction):
    stage_id: str = Field(pattern=r"^pvs_[A-Za-z0-9_-]{8,160}$")


class IdempotentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]+$"
    )


def stage_provider(stage: str) -> tuple[str | None, str | None]:
    if stage == "previs":
        return FAL_PROVIDER_ID, FAL_MODEL_ID
    if stage == "final":
        return COMFY_PROVIDER_ID, COMFY_MODEL_ID
    return None, None


def stage_input_pins(
    stage: str, snapshot: Mapping[str, Any], *, external: bool = False
) -> list[dict[str, Any]]:
    roles = (
        []
        if stage == "previs"
        else ["source"]
        if stage == "depth"
        else ["depth", "character"]
    )
    if (
        stage == "final"
        and not external
        and snapshot.get("final_settings", {}).get("audio_policy") == "source"
    ):
        roles.append("source")
    return [dict(snapshot[role]) for role in roles if snapshot.get(role) is not None]


def stage_run_request(stage: Mapping[str, Any]) -> dict[str, Any]:
    kind, snapshot = stage["stage"], copy.deepcopy(stage["request_snapshot"])
    _require(kind in {"previs", "depth", "final"}, "previs_stage_invalid")
    provider, model = stage_provider(kind)
    prompt = snapshot.get("actual_prompt", "")
    envelope = {
        "schema_version": 1,
        "session_id": stage["session_id"],
        "stage_id": stage["stage_id"],
        "stage": kind,
        "request_digest": stage["request_digest"],
        "dependency_digest": stage["dependency_digest"],
        "request_snapshot": snapshot,
        "output_policy": "generated_output"
        if kind == "final"
        else "private_intermediate",
    }
    if kind != "depth":
        _require(stage.get("approval") is not None, "previs_approval_required", 409)
        envelope["approval"] = copy.deepcopy(stage["approval"])
    result = {
        "purpose": "video_previs",
        "output_kind": "video",
        "executor_kind": "local_media" if kind == "depth" else "remote_video",
        "input_asset_ids": list(
            dict.fromkeys(pin["asset_id"] for pin in stage_input_pins(kind, snapshot))
        ),
        "prompt": prompt,
        "previs_video": envelope,
    }
    if provider:
        result.update(provider_id=provider, model_id=model)
    return result


def _public_stage(stage: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy({k: v for k, v in stage.items() if not k.startswith("_")})


def _public_session(
    session: Mapping[str, Any], stages: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        **copy.deepcopy({k: v for k, v in session.items() if not k.startswith("_")}),
        "stages": [_public_stage(item) for item in stages],
    }


class _MemoryTransaction:
    def __init__(self, store: Any, scope: Any, session: dict, stages: list[dict]):
        self.store, self.scope, self.session, self.stages = (
            store,
            scope,
            session,
            stages,
        )

    async def enqueue(self, request: dict, key: str):
        result = await self.store.run_store.create_run(
            self.scope, request, idempotency_key=key
        )
        return _get(result, "run", result)


class InMemoryPrevisVideoStore:
    """明示的なunit/fixture用。productionはPostgresPrevisVideoStoreを使用。"""

    def __init__(self, run_store: Any):
        self.run_store = run_store
        self._sessions: dict[tuple[str, str, str], dict] = {}
        self._stages: dict[tuple[str, str, str], list[dict]] = {}
        self._creation_keys: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._lock = asyncio.Lock()

    async def create_session(self, scope, document, key, request_digest):
        scope_key = _scope(scope, write=True)
        idem = (*scope_key, str(_get(scope, "principal_id")), key)
        async with self._lock:
            if idem in self._creation_keys:
                prior_digest, session_id = self._creation_keys[idem]
                _require(
                    prior_digest == request_digest, "previs_idempotency_conflict", 409
                )
                return copy.deepcopy(self._sessions[(*scope_key, session_id)])
            skey = (*scope_key, document["session_id"])
            self._sessions[skey], self._stages[skey] = copy.deepcopy(document), []
            self._creation_keys[idem] = request_digest, document["session_id"]
            return copy.deepcopy(document)

    async def list_sessions(self, scope):
        pair = _scope(scope)
        return [
            copy.deepcopy(item)
            for key, item in self._sessions.items()
            if key[:2] == pair
        ]

    @asynccontextmanager
    async def transaction(self, scope, session_id):
        key = (*_scope(scope), session_id)
        async with self._lock:
            _require(key in self._sessions, "previs_session_not_found", 404)
            document, stages = (
                copy.deepcopy(self._sessions[key]),
                copy.deepcopy(self._stages[key]),
            )
            tx = _MemoryTransaction(self, scope, document, stages)
            yield tx
            self._sessions[key], self._stages[key] = document, stages


class PrevisVideoService:
    def __init__(
        self,
        store: Any,
        run_store: Any,
        *,
        asset_resolver=None,
        capability_resolver=None,
        quote_resolver=None,
    ):
        self.store, self.run_store = store, run_store
        self.asset_resolver, self.capability_resolver, self.quote_resolver = (
            asset_resolver,
            capability_resolver,
            quote_resolver,
        )

    async def capabilities(self, scope):
        _scope(scope)
        if self.capability_resolver:
            return await _await(self.capability_resolver(scope))
        return {
            name: {
                "available": False,
                "reason": "previs_runtime_unconfigured",
                "provider_id": stage_provider(name)[0],
                "model_id": stage_provider(name)[1],
                "limits": {},
            }
            for name in ("previs", "depth", "final")
        }

    async def _ready(self, scope, stage):
        capabilities = await self.capabilities(scope)
        current = capabilities.get(stage, {})
        _require(
            current.get("available") is True,
            str(current.get("reason") or "previs_stage_unavailable"),
            503,
        )

    async def _asset_metadata(self, scope, asset_id, checksum):
        # resolve_asset_metadataは既存画像生成専用。動画は既存の汎用media境界で読む。
        resolver = getattr(self.run_store, "resolve_h3_media_metadata", None)
        if callable(resolver):
            try:
                return await _await(
                    resolver(
                        scope,
                        source_type="asset",
                        source_id=asset_id,
                        expected_checksum=checksum,
                    )
                )
            except ScopeViolation as exc:
                raise PrevisVideoError("previs_source_not_found", 404) from exc
            except ValueError as exc:
                raise PrevisVideoError(
                    "previs_source_checksum_changed", 409
                ) from exc
        # 単体fixtureの小さなRunStoreだけが旧metadata seamを使う。
        try:
            return await self.run_store.resolve_asset_metadata(scope, asset_id)
        except (KeyError, ScopeViolation) as exc:
            raise PrevisVideoError("previs_source_not_found", 404) from exc

    async def _pin(self, scope, raw, media):
        pin = AssetPin.model_validate(raw)
        if self.asset_resolver:
            result = await _await(
                self.asset_resolver(
                    scope, pin.model_dump(mode="json"), expected_media=media
                )
            )
            resolved = AssetPin.model_validate(result)
            _require(
                (resolved.source_type, resolved.source_id, resolved.checksum)
                == (pin.source_type, pin.source_id, pin.checksum),
                "previs_source_identity_changed",
                409,
            )
            _require(
                resolved.asset_id
                and (resolved.mime_type or "").startswith(media + "/"),
                "previs_source_media_invalid",
            )
            return resolved.model_dump(mode="json")
        asset_id = pin.source_id
        if pin.source_type == "output_version":
            reference = await self.run_store.resolve_output_version_reference(
                scope,
                pin.source_id,
                expected_checksum=pin.checksum,
                expected_media=media,
            )
            asset_id = reference["asset_id"]
        metadata = await self._asset_metadata(scope, asset_id, pin.checksum)
        _require(
            (_get(metadata, "workspace_id"), _get(metadata, "project_id"))
            == _scope(scope),
            "previs_source_not_found",
            404,
        )
        _require(
            str(_get(metadata, "state")) == "ready", "previs_source_not_ready", 409
        )
        _require(
            _get(metadata, "checksum") == pin.checksum,
            "previs_source_checksum_changed",
            409,
        )
        _require(
            str(_get(metadata, "mime_type", "")).startswith(media + "/"),
            "previs_source_media_invalid",
        )
        result = {
            **pin.model_dump(mode="json"),
            "asset_id": asset_id,
            "mime_type": _get(metadata, "mime_type"),
        }
        result.update(
            {
                key: _get(metadata, key) or None
                for key in ("width", "height", "duration_ms")
            }
        )
        return AssetPin.model_validate(result).model_dump(mode="json")

    async def _quote(self, scope, stage, snapshot, *, egress_approval=None):
        provider, model = stage_provider(stage)
        if stage == "final" and egress_approval is None:
            return None
        if self.quote_resolver:
            if stage == "final":
                raw = await _await(
                    self.quote_resolver(
                        scope,
                        stage,
                        copy.deepcopy(snapshot),
                        egress_approval=copy.deepcopy(egress_approval),
                    )
                )
            else:
                raw = await _await(
                    self.quote_resolver(scope, stage, copy.deepcopy(snapshot))
                )
        else:
            raw = {
                "provider_id": provider,
                "model_id": model,
                "currency": "USD" if stage == "previs" else "COMFY_CREDITS",
                "source": "unavailable",
                "expires_at": (datetime.now(UTC) + timedelta(minutes=5)).isoformat(),
            }
        quote = CostQuote.model_validate(raw)
        _require(
            (quote.provider_id, quote.model_id) == (provider, model),
            "previs_quote_provider_mismatch",
        )
        return quote.model_dump(mode="json")

    async def create_session(self, scope, payload):
        _scope(scope, write=True)
        request = SessionCreate.model_validate(payload)
        timestamp = now_iso()
        document = {
            "session_id": new_id("pvp"),
            "title": request.title,
            "revision": 1,
            "direction_prompt": "",
            "finish_prompt": "",
            "source": None,
            "character": None,
            "previs_settings": PrevisSettings().model_dump(mode="json"),
            "depth_settings": canonical_depth_settings(),
            "final_settings": FinalSettings().model_dump(mode="json"),
            "selected_previs_stage_id": None,
            "adopted_final_stage_id": None,
            "created_at": timestamp,
            "updated_at": timestamp,
            "_actions": {},
        }
        result = await self.store.create_session(
            scope, document, request.idempotency_key, digest({"title": request.title})
        )
        return await self.get_session(scope, result["session_id"])

    async def list_sessions(self, scope):
        documents = await self.store.list_sessions(scope)
        return {
            "items": [
                {k: v for k, v in item.items() if not k.startswith("_")}
                for item in sorted(
                    documents, key=lambda value: value["updated_at"], reverse=True
                )
            ]
        }

    def _agent_work_order(self, session, stages, request):
        parent = None
        candidate_revision = 1
        if request.parent_stage_id is not None:
            parent = next(
                (
                    item
                    for item in stages
                    if item["stage_id"] == request.parent_stage_id
                ),
                None,
            )
            _require(parent is not None, "previs_stage_not_found", 404)
            provenance = _get(parent, "result_metadata", {}).get(
                "agent_provenance", {}
            )
            _require(
                parent["stage"] == "previs"
                and parent["status"] == "succeeded"
                and parent.get("output") is not None
                and parent.get("origin") == "agent_import"
                and provenance.get("agent") == request.agent,
                "previs_agent_revision_parent_invalid",
                409,
            )
            candidate_revision = int(provenance.get("candidate_revision") or 0) + 1
        _require(
            str(session.get("direction_prompt") or "").strip(),
            "previs_direction_required",
        )
        brief = {
            "title": session["title"],
            "direction_prompt": session["direction_prompt"],
            "previs_settings": copy.deepcopy(session["previs_settings"]),
            "source": copy.deepcopy(session.get("source")),
            "character": copy.deepcopy(session.get("character")),
        }
        document = {
            "schema_version": 1,
            "kind": "previs_agent_work_order",
            "agent": request.agent,
            "agent_label": AGENT_LABELS[request.agent],
            "session_id": session["session_id"],
            "source_revision": session["revision"],
            "candidate_revision": candidate_revision,
            "parent_stage_id": request.parent_stage_id,
            "brief": brief,
            "prior_candidate": (
                {
                    "checksum": parent["output"]["checksum"],
                    "duration_ms": _get(parent, "result_metadata", {}).get(
                        "duration_ms"
                    ),
                    "fps": _get(parent, "result_metadata", {}).get("fps"),
                    "camera_timing": copy.deepcopy(
                        _get(parent, "result_metadata", {}).get("camera_timing", [])
                    ),
                    "action_timing": copy.deepcopy(
                        _get(parent, "result_metadata", {}).get("action_timing", [])
                    ),
                }
                if parent is not None
                else None
            ),
            "delivery_contract": {
                "method": "user_upload_to_generation_studio",
                "accepted_media": "video/*",
                "required_facts": [
                    "duration_ms",
                    "fps",
                    "camera_timing",
                    "action_timing",
                ],
                "external_execution_started": False,
                "workbench_connection_created": False,
                "instruction_only": True,
                "references_transferred": False,
                "reference_attachment": "user_must_attach_manually",
            },
            "timing_format": {
                "unit": "milliseconds",
                "cue": ["start_ms", "end_ms", "description"],
            },
        }
        try:
            reject_secret_or_path(document, "previs.agent_work_order")
            _reject_prompt_sources(document, "previs.agent_work_order")
        except ValueError as exc:
            raise PrevisVideoError("previs_agent_work_order_unsafe") from exc
        return {
            **copy.deepcopy(document),
            "work_order_digest": digest(document),
            "instruction": json.dumps(document, ensure_ascii=False, indent=2),
        }

    async def _agent_session_snapshot(self, scope, session):
        verified = copy.deepcopy(session)
        for key, media in (("source", "video"), ("character", "image")):
            if verified.get(key) is not None:
                verified[key] = await self._pin(scope, verified[key], media)
        return verified

    async def export_agent_work_order(self, scope, session_id, payload):
        _scope(scope, write=True)
        request = AgentWorkOrderRequest.model_validate(payload)
        async with self.store.transaction(scope, session_id) as tx:
            _require(
                tx.session["revision"] == request.expected_revision,
                "previs_revision_conflict",
                409,
            )
            verified = await self._agent_session_snapshot(scope, tx.session)
            return self._agent_work_order(verified, tx.stages, request)

    async def import_agent_candidate(self, scope, session_id, payload):
        _scope(scope, write=True)
        request = AgentCandidateImport.model_validate(payload)
        body = request.model_dump(mode="json")
        action = {"operation": "import_agent_candidate", **body}
        async with self.store.transaction(scope, session_id) as tx:
            replay = self._replay(tx, request.idempotency_key, action)
            if replay:
                return _public_session(tx.session, tx.stages)
            _require(
                tx.session["revision"] == request.expected_revision,
                "previs_revision_conflict",
                409,
            )
            verified = await self._agent_session_snapshot(scope, tx.session)
            work_order = self._agent_work_order(
                verified,
                tx.stages,
                AgentWorkOrderRequest(
                    expected_revision=request.expected_revision,
                    agent=request.agent,
                    parent_stage_id=request.parent_stage_id,
                ),
            )
            _require(
                request.source_revision == work_order["source_revision"],
                "previs_agent_source_revision_stale",
                409,
            )
            _require(
                request.work_order_digest == work_order["work_order_digest"],
                "previs_agent_work_order_stale",
                409,
            )
            output = await self._pin(scope, body["output"], "video")
            resolved_duration = output.get("duration_ms")
            if resolved_duration is not None:
                _require(
                    type(resolved_duration) is int and resolved_duration > 0,
                    "previs_agent_duration_unverified",
                    409,
                )
                tolerance_ms = max(50, round(1_000 / request.fps))
                _require(
                    abs(resolved_duration - request.duration_ms) <= tolerance_ms,
                    "previs_agent_duration_mismatch",
                    409,
                )
                duration_ms = resolved_duration
                duration_basis = "asset_metadata"
            else:
                duration_ms = request.duration_ms
                duration_basis = "browser_media_metadata"
            for cue in (*request.camera_timing, *request.action_timing):
                _require(
                    cue.end_ms <= duration_ms,
                    "previs_agent_timing_out_of_range",
                )
            provenance = {
                "agent": request.agent,
                "agent_label": AGENT_LABELS[request.agent],
                "delivery": "user_uploaded",
                "connection_state": "not_connected",
                "source_revision": request.source_revision,
                "candidate_revision": work_order["candidate_revision"],
                "parent_stage_id": request.parent_stage_id,
                "work_order_digest": request.work_order_digest,
            }
            camera_timing = [
                item.model_dump(mode="json") for item in request.camera_timing
            ]
            action_timing = [
                item.model_dump(mode="json") for item in request.action_timing
            ]
            try:
                reject_secret_or_path(
                    {
                        "camera_timing": camera_timing,
                        "action_timing": action_timing,
                    },
                    "previs.agent_result",
                )
                _reject_prompt_sources(
                    {
                        "camera_timing": camera_timing,
                        "action_timing": action_timing,
                    },
                    "previs.agent_result",
                )
            except ValueError as exc:
                raise PrevisVideoError("previs_agent_timing_unsafe") from exc
            agent_result = {
                "output": copy.deepcopy(output),
                "duration_ms": duration_ms,
                "duration_basis": duration_basis,
                "fps": request.fps,
                "fps_basis": "agent_declared",
                "camera_timing": camera_timing,
                "action_timing": action_timing,
                "agent_provenance": provenance,
            }
            snapshot = {
                "direction_prompt": tx.session["direction_prompt"],
                "previs_settings": copy.deepcopy(tx.session["previs_settings"]),
                "agent_work_order": {
                    key: copy.deepcopy(work_order[key])
                    for key in (
                        "agent",
                        "source_revision",
                        "candidate_revision",
                        "parent_stage_id",
                        "work_order_digest",
                    )
                },
                "agent_result": copy.deepcopy(agent_result),
            }
            stage = self._new_stage(tx, "previs", snapshot, state="succeeded")
            stage["origin"] = "agent_import"
            stage["parent_stage_id"] = request.parent_stage_id
            stage["output"] = copy.deepcopy(agent_result["output"])
            stage["result_metadata"] = {
                key: copy.deepcopy(value)
                for key, value in agent_result.items()
                if key != "output"
            }
            tx.session["revision"] += 1
            tx.session["updated_at"] = now_iso()
            self._remember(tx, request.idempotency_key, action, stage["stage_id"])
            return _public_session(tx.session, tx.stages)

    async def update_session(self, scope, session_id, payload):
        _scope(scope, write=True)
        request = SessionPatch.model_validate(payload)
        body = request.model_dump(mode="json", exclude_unset=True)
        for key, media in (("source", "video"), ("character", "image")):
            if key in body and body[key] is not None:
                body[key] = await self._pin(scope, body[key], media)
        if body.get("depth_settings") is not None:
            body["depth_settings"] = canonical_depth_settings(body["depth_settings"])
        async with self.store.transaction(scope, session_id) as tx:
            _require(
                tx.session["revision"] == request.expected_revision,
                "previs_revision_conflict",
                409,
            )
            for key, value in body.items():
                if key != "expected_revision":
                    if value is None and key not in {"source", "character"}:
                        raise PrevisVideoError("previs_setting_cannot_be_null")
                    tx.session[key] = value
            if "source" in body:
                tx.session["selected_previs_stage_id"] = None
            tx.session["revision"] += 1
            tx.session["updated_at"] = now_iso()
            return _public_session(tx.session, tx.stages)

    def _stage(self, tx, stage_id):
        result = next(
            (item for item in tx.stages if item["stage_id"] == stage_id), None
        )
        _require(result is not None, "previs_stage_not_found", 404)
        return result

    def _replay(self, tx, key, body):
        prior = tx.session.setdefault("_actions", {}).get(key)
        if prior:
            _require(
                prior["digest"] == digest(body), "previs_idempotency_conflict", 409
            )
            return prior
        return None

    def _remember(self, tx, key, body, stage_id):
        tx.session.setdefault("_actions", {})[key] = {
            "digest": digest(body),
            "stage_id": stage_id,
        }

    def _new_stage(
        self, tx, kind, snapshot, *, state="awaiting_approval", depth_stage_id=None
    ):
        dependency = (
            digest(
                {
                    "source": snapshot.get("source"),
                    "depth_settings": snapshot.get("depth_settings"),
                }
            )
            if kind == "depth"
            else digest(snapshot)
        )
        item = {
            "stage_id": new_id("pvs"),
            "session_id": tx.session["session_id"],
            "stage": kind,
            "request_digest": digest(snapshot),
            "request_snapshot": snapshot,
            "dependency_digest": dependency,
            "depth_stage_id": depth_stage_id,
            "run_id": None,
            "status": state,
            "output": None,
            "output_version_id": None,
            "quote": None,
            "approval": None,
            "egress_approval": None,
            "needs_egress_approval": kind == "final",
            "estimate_error_code": None,
            "error_code": None,
            "provider_generation_id": None,
            "provider_generation_state": None,
            "can_resume_result": False,
            "result_metadata": {},
            "cancellation": {
                "studio_cancelled": False,
                "external_stop_confirmed": False,
                "charges_may_apply": False,
            },
            "created_at": now_iso(),
        }
        tx.stages.append(item)
        return item

    async def _enqueue(self, tx, stage, key):
        run = await tx.enqueue(stage_run_request(stage), key)
        stage["run_id"] = _get(run, "run_id")
        stage["status"] = str(_get(run, "status", "queued"))
        return stage

    async def _depth(self, scope, tx, source, settings):
        capabilities = await self.capabilities(scope)
        identity = capabilities.get("depth", {}).get("execution_identity")
        _require(
            isinstance(identity, dict) and identity,
            "previs_depth_identity_unavailable",
            503,
        )
        settings = {**settings, "execution_identity": copy.deepcopy(identity)}
        snapshot = {"source": source, "depth_settings": settings}
        key = digest(snapshot)
        cached = next(
            (
                s
                for s in reversed(tx.stages)
                if s["stage"] == "depth"
                and s["request_digest"] == key
                and s["status"] not in {"failed", "cancelled", "quarantined"}
            ),
            None,
        )
        if cached:
            return cached
        await self._ready(scope, "depth")
        stage = self._new_stage(tx, "depth", snapshot, state="queued")
        return await self._enqueue(tx, stage, "previs-depth:" + stage["stage_id"])

    async def prepare_stage(self, scope, session_id, stage, payload):
        _scope(scope, write=True)
        _require(stage in {"previs", "depth", "final"}, "previs_stage_invalid")
        request = StageAction.model_validate(payload)
        action = {"stage": stage, **request.model_dump(mode="json")}
        async with self.store.transaction(scope, session_id) as tx:
            replay = self._replay(tx, request.idempotency_key, action)
            if replay:
                return _public_stage(self._stage(tx, replay["stage_id"]))
            _require(
                tx.session["revision"] == request.expected_revision,
                "previs_revision_conflict",
                409,
            )
            await self._reconcile_tx(scope, tx)
            document = tx.session
            if stage == "previs":
                _require(
                    document["direction_prompt"].strip(), "previs_direction_required"
                )
                settings = copy.deepcopy(document["previs_settings"])
                prompt = document["direction_prompt"]
                if settings["faceless_preset"]:
                    prompt = FACELESS_PRESET + "\n" + prompt
                _require(len(prompt) <= 50000, "previs_prompt_too_long")
                snapshot = {
                    "direction_prompt": document["direction_prompt"],
                    "actual_prompt": prompt,
                    "previs_settings": settings,
                }
                result = self._new_stage(tx, stage, snapshot)
                result["quote"] = await self._quote(scope, stage, snapshot)
            else:
                _require(document.get("source"), "previs_source_required")
                source = await self._pin(scope, document["source"], "video")
                character = None
                if stage == "final":
                    _require(document.get("character"), "previs_character_required")
                    _require(
                        document["finish_prompt"].strip(),
                        "previs_finish_prompt_required",
                    )
                    character = await self._pin(scope, document["character"], "image")
                depth = await self._depth(
                    scope, tx, source, copy.deepcopy(document["depth_settings"])
                )
                if stage == "depth":
                    result = depth
                else:
                    snapshot = {
                        "source": source,
                        "character": character,
                        "depth": depth["output"],
                        "depth_settings": copy.deepcopy(
                            depth["request_snapshot"]["depth_settings"]
                        ),
                        "finish_prompt": document["finish_prompt"],
                        "actual_prompt": document["finish_prompt"],
                        "final_settings": copy.deepcopy(document["final_settings"]),
                    }
                    result = self._new_stage(
                        tx,
                        stage,
                        snapshot,
                        state="awaiting_approval"
                        if depth["output"]
                        else "waiting_depth",
                        depth_stage_id=depth["stage_id"],
                    )
                    if depth["output"]:
                        result["quote"] = await self._quote(scope, stage, snapshot)
            self._remember(tx, request.idempotency_key, action, result["stage_id"])
            tx.session["updated_at"] = now_iso()
            return _public_stage(result)

    def _check_quote(self, quote, approval):
        _require(quote is not None, "previs_quote_required", 409)
        _require(
            quote["maximum_cost_micros"] is not None
            and quote["estimated_cost_micros"] is not None,
            "previs_cost_unknown",
            409,
        )
        _require(
            datetime.fromisoformat(quote["expires_at"]) > datetime.now(UTC),
            "previs_quote_expired",
            409,
        )
        _require(
            approval["quote_id"] == quote["quote_id"]
            and approval["currency"] == quote["currency"],
            "previs_quote_changed",
            409,
        )
        _require(
            approval["max_cost_micros"] >= quote["maximum_cost_micros"],
            "previs_budget_insufficient",
            409,
        )

    async def approve_egress(self, scope, session_id, stage_id, payload):
        """素材送信だけ先に承認し、課金generationを行わず正規見積を得る。"""
        _scope(scope, write=True)
        request = EgressApprovalRequest.model_validate(payload)
        action = {
            "operation": "approve_egress",
            "stage_id": stage_id,
            **request.model_dump(mode="json"),
        }
        async with self.store.transaction(scope, session_id) as tx:
            prior = self._replay(tx, request.idempotency_key, action)
            await self._reconcile_tx(scope, tx)
            stage = self._stage(tx, stage_id)
            _require(
                stage["stage"] == "final"
                and stage["status"] == "awaiting_approval"
                and stage["run_id"] is None,
                "previs_not_awaiting_approval",
                409,
            )
            _require(
                stage["request_digest"] == request.expected_request_digest,
                "previs_approval_stale",
                409,
            )
            if prior and stage["quote"] is not None:
                return _public_stage(stage)
            await self._ready(scope, "final")
            for pin in stage_input_pins(
                "final", stage["request_snapshot"], external=True
            ):
                await self._pin(
                    scope,
                    pin,
                    "image" if pin["mime_type"].startswith("image/") else "video",
                )
            if stage["egress_approval"] is None:
                grant = {
                    "provider_id": COMFY_PROVIDER_ID,
                    "model_id": COMFY_MODEL_ID,
                    "stage_id": stage_id,
                    "request_digest": stage["request_digest"],
                    "external_asset_ids": [
                        pin["asset_id"]
                        for pin in stage_input_pins(
                            "final", stage["request_snapshot"], external=True
                        )
                    ],
                    "external_egress_approved": True,
                    "billing_approved": False,
                    "principal_id": str(_get(scope, "principal_id")),
                    "approved_at": now_iso(),
                }
                grant["approval_digest"] = digest(grant)
                stage["egress_approval"] = grant
            stage["needs_egress_approval"] = False
            self._remember(tx, request.idempotency_key, action, stage_id)
            snapshot, grant = (
                copy.deepcopy(stage["request_snapshot"]),
                copy.deepcopy(stage["egress_approval"]),
            )
        # 素材送信より先に承認を永続化し、外部呼出し中にDBロックを保持しない。
        # 生成しない有界callbackからは署名URLを保存しない。
        try:
            quote = await asyncio.wait_for(
                self._quote(scope, "final", snapshot, egress_approval=grant),
                timeout=180,
            )
            estimate_error = None
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 -- 外部adapter例外を秘密情報なしの固定codeへ変換
            quote, estimate_error = None, "previs_estimate_unavailable"
        async with self.store.transaction(scope, session_id) as tx:
            stage = self._stage(tx, stage_id)
            _require(
                stage["request_digest"] == request.expected_request_digest
                and stage["run_id"] is None,
                "previs_approval_stale",
                409,
            )
            if stage["status"] == "cancelled":
                return _public_stage(stage)
            stage["quote"], stage["estimate_error_code"] = quote, estimate_error
            return _public_stage(stage)

    async def approve_stage(self, scope, session_id, stage_id, payload):
        _scope(scope, write=True)
        request = ApprovalRequest.model_validate(payload)
        action = {
            "stage_id": stage_id,
            "operation": "approve",
            **request.model_dump(mode="json"),
        }
        async with self.store.transaction(scope, session_id) as tx:
            prior = self._replay(tx, request.idempotency_key, action)
            if prior:
                return _public_stage(self._stage(tx, stage_id))
            await self._reconcile_tx(scope, tx)
            stage = self._stage(tx, stage_id)
            _require(
                stage["status"] == "awaiting_approval"
                and stage["stage"] != "depth"
                and stage["run_id"] is None,
                "previs_not_awaiting_approval",
                409,
            )
            _require(
                stage["request_digest"] == request.expected_request_digest,
                "previs_approval_stale",
                409,
            )
            await self._ready(scope, stage["stage"])
            if stage["stage"] == "final":
                _require(
                    stage.get("egress_approval")
                    and stage["egress_approval"]["request_digest"]
                    == stage["request_digest"],
                    "previs_egress_approval_required",
                    409,
                )
            self._check_quote(stage["quote"], request.model_dump(mode="json"))
            for pin in stage_input_pins(stage["stage"], stage["request_snapshot"]):
                await self._pin(
                    scope,
                    pin,
                    "image" if pin["mime_type"].startswith("image/") else "video",
                )
            provider, model = stage_provider(stage["stage"])
            approval = {
                "provider_id": provider,
                "model_id": model,
                "stage": stage["stage"],
                "stage_id": stage_id,
                "request_digest": stage["request_digest"],
                "external_asset_ids": [
                    pin["asset_id"]
                    for pin in stage_input_pins(
                        stage["stage"], stage["request_snapshot"], external=True
                    )
                ],
                "external_egress_approved": True,
                "billing_approved": True,
                "max_cost_micros": request.max_cost_micros,
                "currency": request.currency,
                "quote_id": request.quote_id,
                "quote": copy.deepcopy(stage["quote"]),
                "approved_at": now_iso(),
                "principal_id": str(_get(scope, "principal_id")),
            }
            approval["approval_digest"] = digest(approval)
            stage["approval"] = approval
            await self._enqueue(tx, stage, "previs-generate:" + stage_id)
            self._remember(tx, request.idempotency_key, action, stage_id)
            return _public_stage(stage)

    async def _reconcile_tx(self, scope, tx):
        for stage in tx.stages:
            if not stage["run_id"]:
                continue
            run = await self.run_store.get_run(scope, stage["run_id"])
            stage["status"] = str(_get(run, "status"))
            stage["provider_generation_id"] = _get(run, "provider_generation_id")
            stage["provider_generation_state"] = _get(run, "provider_generation_state")
            stage["error_code"] = _get(run, "quarantine_reason")
            stage["can_resume_result"] = bool(
                stage["provider_generation_id"]
                and stage["provider_generation_state"] == "succeeded"
                and bool(_get(run, "provider_execution_receipt"))
                and stage["status"] in {"failed", "quarantined"}
                and stage["error_code"] in RECOVERABLE_RESULT_CODES
            )
            stage["cancellation"] = {
                "studio_cancelled": stage["status"] == "cancelled"
                or bool(_get(run, "cancel_requested")),
                "external_stop_confirmed": stage["provider_generation_state"]
                == "cancelled",
                "charges_may_apply": stage["stage"] != "depth"
                and (
                    stage["provider_generation_state"] is not None
                    or stage["provider_generation_id"] is not None
                )
                and stage["provider_generation_state"] != "cancelled",
            }
            if stage["status"] == "succeeded" and _get(run, "output_version_id"):
                source_id = _get(run, "output_version_id")
                ref = await self.run_store.resolve_output_version_reference(
                    scope, source_id, expected_media="video"
                )
                stage["output"] = await self._pin(
                    scope,
                    {
                        "source_type": "output_version",
                        "source_id": source_id,
                        "checksum": ref["checksum"],
                    },
                    "video",
                )
                stage["output_version_id"] = source_id
                metadata = await self._asset_metadata(
                    scope, ref["asset_id"], ref["checksum"]
                )
                result = _get(metadata, "metadata", {}).get("previs_video_result", {})
                safe_result = {}
                # CAS重複排除で別candidateのAsset metadataが残る場合は採用しない。
                if (
                    isinstance(result, Mapping)
                    and result.get("run_id") == stage["run_id"]
                ):
                    expanded = result.get("expanded_prompt")
                    if (
                        expanded is None
                        or isinstance(expanded, str)
                        and len(expanded) <= 50000
                    ):
                        safe_result["expanded_prompt"] = expanded
                    actual = result.get("actual_cost_micros")
                    if actual is None or type(actual) is int and actual >= 0:
                        safe_result["actual_cost_micros"] = actual
                    currency = result.get("currency")
                    if isinstance(currency, str) and 0 < len(currency) <= 32:
                        safe_result["currency"] = currency
                stage["result_metadata"] = safe_result
        for stage in tx.stages:
            if stage["status"] != "waiting_depth":
                continue
            depth = self._stage(tx, stage["depth_stage_id"])
            if depth["output"]:
                stage["request_snapshot"]["depth"] = copy.deepcopy(depth["output"])
                stage["request_digest"] = digest(stage["request_snapshot"])
                stage["dependency_digest"] = digest(stage["request_snapshot"])
                stage["quote"] = await self._quote(
                    scope, "final", stage["request_snapshot"]
                )
                stage["status"] = "awaiting_approval"
                stage["error_code"] = None
            elif depth["status"] in {"failed", "quarantined", "cancelled"}:
                stage["error_code"] = "previs_depth_dependency_failed"

    async def get_session(self, scope, session_id):
        async with self.store.transaction(scope, session_id) as tx:
            await self._reconcile_tx(scope, tx)
            return _public_session(tx.session, tx.stages)

    async def reconcile_session(self, scope, session_id):
        return await self.get_session(scope, session_id)

    async def record_stage_output(self, scope, run):
        envelope = _get(run, "request_json", {}).get("previs_video", {})
        return await self.get_session(scope, envelope["session_id"])

    async def adopt(self, scope, session_id, payload):
        _scope(scope, write=True)
        request = AdoptRequest.model_validate(payload)
        action = {"operation": "adopt", **request.model_dump(mode="json")}
        async with self.store.transaction(scope, session_id) as tx:
            if self._replay(tx, request.idempotency_key, action):
                return _public_session(tx.session, tx.stages)
            _require(
                tx.session["revision"] == request.expected_revision,
                "previs_revision_conflict",
                409,
            )
            await self._reconcile_tx(scope, tx)
            stage = self._stage(tx, request.stage_id)
            _require(
                stage["status"] == "succeeded"
                and stage["output"]
                and stage["stage"] in {"previs", "final"},
                "previs_candidate_not_ready",
                409,
            )
            if stage["stage"] == "previs":
                verified_output = await self._pin(scope, stage["output"], "video")
                _require(
                    (
                        verified_output["source_type"],
                        verified_output["source_id"],
                        verified_output["checksum"],
                    )
                    == (
                        stage["output"]["source_type"],
                        stage["output"]["source_id"],
                        stage["output"]["checksum"],
                    ),
                    "previs_source_identity_changed",
                    409,
                )
                tx.session["source"] = copy.deepcopy(verified_output)
                tx.session["selected_previs_stage_id"] = stage["stage_id"]
                tx.session["adopted_final_stage_id"] = None
            else:
                tx.session["adopted_final_stage_id"] = stage["stage_id"]
            tx.session["revision"] += 1
            tx.session["updated_at"] = now_iso()
            self._remember(tx, request.idempotency_key, action, stage["stage_id"])
            return _public_session(tx.session, tx.stages)

    async def cancel_stage(self, scope, session_id, stage_id, payload):
        _scope(scope, write=True)
        request = IdempotentAction.model_validate(payload)
        action = {"operation": "cancel", "stage_id": stage_id}
        async with self.store.transaction(scope, session_id) as tx:
            stage = self._stage(tx, stage_id)
            if self._replay(tx, request.idempotency_key, action):
                return _public_stage(stage)
            if stage["run_id"]:
                await self.run_store.cancel(scope, stage["run_id"])
                await self._reconcile_tx(scope, tx)
            else:
                stage["status"] = "cancelled"
                stage["cancellation"]["studio_cancelled"] = True
            self._remember(tx, request.idempotency_key, action, stage_id)
            return _public_stage(stage)

    async def resume_result(self, scope, session_id, stage_id, payload):
        _scope(scope, write=True)
        request = IdempotentAction.model_validate(payload)
        action = {"operation": "resume", "stage_id": stage_id}
        async with self.store.transaction(scope, session_id) as tx:
            stage = self._stage(tx, stage_id)
            if self._replay(tx, request.idempotency_key, action):
                return _public_stage(stage)
            await self._reconcile_tx(scope, tx)
            _require(
                stage["can_resume_result"], "previs_result_resume_unavailable", 409
            )
            await self.run_store.resume_provider_result(scope, stage["run_id"])
            await self._reconcile_tx(scope, tx)
            self._remember(tx, request.idempotency_key, action, stage_id)
            return _public_stage(stage)

    async def validate_execution(self, scope, run):
        request = _get(run, "request_json", {})
        envelope = request.get("previs_video")
        _require(isinstance(envelope, dict), "previs_snapshot_missing")
        async with self.store.transaction(scope, envelope["session_id"]) as tx:
            stage = self._stage(tx, envelope["stage_id"])
            _require(
                stage["run_id"] == _get(run, "run_id"), "previs_run_binding_changed"
            )
            prepared = stage_run_request(stage)
            # ingestが追加するprojection key以外の実行snapshotは不変。
            _require(
                all(request.get(key) == value for key, value in prepared.items()),
                "previs_run_snapshot_changed",
            )
            _require(
                stage["request_digest"] == digest(stage["request_snapshot"]),
                "previs_request_digest_changed",
            )
            for pin in stage_input_pins(stage["stage"], stage["request_snapshot"]):
                await self._pin(
                    scope,
                    pin,
                    "image" if pin["mime_type"].startswith("image/") else "video",
                )
            if stage["stage"] != "depth":
                approval = stage["approval"]
                _require(
                    approval["approval_digest"]
                    == digest(
                        {k: v for k, v in approval.items() if k != "approval_digest"}
                    ),
                    "previs_approval_digest_changed",
                )
                if not _get(run, "provider_generation_id"):
                    self._check_quote(approval["quote"], approval)
                    await self._ready(scope, stage["stage"])
            return copy.deepcopy(envelope)
