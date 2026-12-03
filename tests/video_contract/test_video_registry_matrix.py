"""Production-registry and binding-matrix regression gates.

The production registry test uses a deliberately small async-session double:
it exercises the same SQLAlchemy query boundary without requiring a running
PostgreSQL instance.  Real PostgreSQL/restart evidence remains an external
gate and is not faked here.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from apps.api.main import create_app
from generation_studio.core import CoreNotFound
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.models import VideoCapabilityRecord, VideoProfileRecord, WorkflowCapability
from generation_studio.video import (
    IdempotencyConflict,
    PostgresVideoWorkflowRegistry,
    VideoAssetBinding,
    VideoValidationError,
    VideoWorkflowSelector,
    VideoWorkflowUnavailable,
    _project_local_runtime_roles,
    _validate_selector_capability,
)
from generation_studio.local_video_adapters import get_local_video_adapter_spec


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def all(self) -> list[Any]:
        return list(self.rows)


class _RegistrySession:
    def __init__(self, workflow: Any, profile_rows: list[Any], capability_rows: list[Any], runtime_smoke: Any = None) -> None:
        self.workflow = workflow
        self.profile_rows = profile_rows
        self.capability_rows = capability_rows
        self.runtime_smoke = runtime_smoke

    async def scalar(self, query: Any) -> Any:
        entity = query.column_descriptions[0].get("entity")
        if entity is WorkflowCapability:
            return self.runtime_smoke
        return self.workflow

    async def scalars(self, query: Any) -> _Rows:
        entity = query.column_descriptions[0].get("entity")
        if entity is VideoProfileRecord:
            return _Rows(self.profile_rows)
        if entity is VideoCapabilityRecord:
            return _Rows(self.capability_rows)
        raise AssertionError(f"unexpected registry query entity: {entity!r}")


class _RegistrySessionFactory:
    def __init__(self, session: _RegistrySession) -> None:
        self.session = session

    def __call__(self) -> "_RegistrySessionFactory":
        return self

    async def __aenter__(self) -> _RegistrySession:
        return self.session

    async def __aexit__(self, *_args: Any) -> bool:
        return False


def _registry_fixture(scope: ScopeContext, *, profile_enabled: bool = True, profile_verification: str = "verified", model_id: str = "gmd_fake_aaaaaaaa") -> tuple[PostgresVideoWorkflowRegistry, Any, Any, Any]:
    workflow = SimpleNamespace(
        id="wfv_fake_aaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        immutable=True,
    )
    profile = SimpleNamespace(
        id="vpf_fake_aaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        label="I2V profile",
        purpose="video_prompt",
        workflow_selector_id="wsl_fake_aaaaaaaa",
        workflow_version_id=workflow.id,
        render_profile_id="rpf_fake_aaaaaaaa",
        generation_model_ids_json=[model_id],
        adapter_ids_json=["wad_fake_aaaaaaaa"],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame", "reference_picture"],
        supported_codecs_json=["h264"],
        supports_audio=False,
        supports_poster=True,
        verification=profile_verification,
        enabled=profile_enabled,
        created_at="2026-08-08T00:00:00Z",
    )
    capability = SimpleNamespace(
        id="vcap_fake_aaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        name="image_to_video",
        label="Image to Video",
        kind="feature",
        enabled=True,
        verification="verified",
        workflow_selector_ids_json=["wsl_fake_aaaaaaaa"],
        workflow_version_ids_json=[workflow.id],
        render_profile_ids_json=[profile.render_profile_id],
        generation_model_ids_json=[model_id],
        adapter_ids_json=["wad_fake_aaaaaaaa"],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame", "reference_picture"],
        observed_at="2026-08-08T00:00:00Z",
    )
    session = _RegistrySession(workflow, [profile], [capability])
    return PostgresVideoWorkflowRegistry(_RegistrySessionFactory(session)), workflow, profile, capability


def test_postgres_registry_hydrates_scoped_profile_capability_and_roles() -> None:
    scope = _scope()
    registry, workflow, _profile, _capability = _registry_fixture(scope)

    async def exercise() -> None:
        selected = await registry.resolve_video_selector(
            scope,
            "wsl_fake_aaaaaaaa",
            workflow_version_id=workflow.id,
            model_id="gmd_fake_aaaaaaaa",
            adapter_id="wad_fake_aaaaaaaa",
        )
        assert selected.verified is True
        assert selected.render_profile_id == "rpf_fake_aaaaaaaa"
        assert selected.capabilities == ("image_to_video",)
        assert selected.evidence["supported_binding_roles"] == ["first_frame", "reference_picture"]

        capabilities, capability_cursor = await registry.list_capabilities(scope)
        profiles, profile_cursor = await registry.list_profiles(scope)
        assert capability_cursor is None
        assert profile_cursor is None
        assert capabilities[0]["name"] == "image_to_video"
        assert capabilities[0]["supported_binding_roles"] == ["first_frame", "reference_picture"]
        assert profiles[0]["video_profile_id"] == "vpf_fake_aaaaaaaa"
        assert profiles[0]["supported_binding_roles"] == ["first_frame", "reference_picture"]

    asyncio.run(exercise())


def test_postgres_registry_promotes_nested_fl2va_receipt_into_selector_evidence() -> None:
    scope = _scope()
    graph_hash_value = "d" * 64
    model_id = "gmd_fl2va_nested"
    selector_id = "wsl_fl2va_nested"
    workflow_id = "wfv_fl2va_nested"
    adapter_id = "wad_fl2va_nested"
    profile_id = "vpf_fl2va_nested"
    receipt = {
        "status": "verified",
        "receipt_status": "succeeded",
        "receipt_id": "receipt_fl2va_nested",
        "mode": "FL2VA",
        "selector": {"selector_id": selector_id, "workflow_version_id": workflow_id, "generation_model_id": model_id},
        "workflow_version": {"id": workflow_id, "compiled_graph_hash": graph_hash_value},
        "model_pin": {"model_id": model_id, "model_filename": "minimax_h3_fl2va.safetensors", "model_checksum": "f" * 64},
        "node_pins": ["6|MiniMaxH3ImageToVideo|native-v1"],
        "input_sha256": {"first_frame": "a" * 64, "last_frame": "b" * 64},
        "output_sha256": "c" * 64,
        "output_metadata": {"mime_type": "video/mp4", "codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 24, "duration_ms": 1625},
        "gpu": {"device": "cuda:0", "profile": "rtx5090-30gb"},
    }
    workflow = SimpleNamespace(
        id=workflow_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        immutable=True,
        definition_hash=graph_hash_value,
        compiled_graph_hash=graph_hash_value,
        compiled_graph_json={"h3": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {}}},
        runtime_bindings={},
    )
    profile = SimpleNamespace(
        id=profile_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        label="Nested FL2VA profile",
        purpose="video_prompt",
        workflow_selector_id=selector_id,
        workflow_version_id=workflow_id,
        render_profile_id="rpf_fl2va_nested",
        generation_model_ids_json=[model_id],
        adapter_ids_json=[adapter_id],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame", "last_frame"],
        supported_codecs_json=["h264"],
        supports_audio=False,
        supports_poster=True,
        verification="verified",
        enabled=True,
        created_at="2026-08-08T00:00:00Z",
    )
    capability = SimpleNamespace(
        id="vcap_fl2va_nested",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        name="image_to_video",
        label="Image to Video",
        kind="feature",
        enabled=True,
        verification="verified",
        workflow_selector_ids_json=[selector_id],
        workflow_version_ids_json=[workflow_id],
        render_profile_ids_json=[profile.render_profile_id],
        generation_model_ids_json=[model_id],
        adapter_ids_json=[adapter_id],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame", "last_frame"],
        observed_at="2026-08-08T00:00:00Z",
    )
    runtime_smoke = SimpleNamespace(available=True, evidence_json={"status": "verified", "video_mode_evidence": receipt})
    registry = PostgresVideoWorkflowRegistry(_RegistrySessionFactory(_RegistrySession(workflow, [profile], [capability], runtime_smoke)))

    async def exercise() -> None:
        selected = await registry.resolve_video_selector(
            scope,
            selector_id,
            workflow_version_id=workflow_id,
            model_id=model_id,
            adapter_id=adapter_id,
        )
        assert selected.evidence["h3_mode"] == "FL2VA"
        assert selected.evidence["verified_video_modes"] == ["FL2VA"]
        assert selected.evidence["video_mode_evidence"]["receipt_id"] == "receipt_fl2va_nested"
        assert selected.evidence["workflow_version_id"] == workflow_id
        assert selected.evidence["generation_model_id"] == model_id
        # Registryでsanitized DTOへ保存した証拠を、workerが再解決して
        # 同じstrict verifierへ渡す実境界を通す。mode booleanだけでは許可しない。
        from apps.worker.runner import StudioWorker

        worker = object.__new__(StudioWorker)
        worker.scope = scope
        worker.video_store = SimpleNamespace(workflow_registry=registry)
        run = SimpleNamespace(
            principal_id=scope.principal_id,
            request_json={
                "purpose": "video_prompt", "h3_mode": "FL2VA",
                "video_selector_id": selector_id, "workflow_version_id": workflow_id,
                "model_id": model_id, "adapter_id": adapter_id,
            },
        )
        assert await worker._verified_video_modes(
            run,
            {"version_id": workflow_id, "immutable": True, "compiled_graph_hash": graph_hash_value},
        ) == ("FL2VA",)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("profile_enabled", "profile_verification", "requested_model"),
    [
        (False, "verified", "gmd_fake_aaaaaaaa"),
        (True, "unverified", "gmd_fake_aaaaaaaa"),
        (True, "verified", "gmd_other_aaaaaaaa"),
    ],
)
def test_postgres_registry_fails_closed_for_disabled_or_mismatched_profile(
    profile_enabled: bool,
    profile_verification: str,
    requested_model: str,
) -> None:
    scope = _scope()
    registry, workflow, _profile, _capability = _registry_fixture(
        scope,
        profile_enabled=profile_enabled,
        profile_verification=profile_verification,
    )

    async def exercise() -> None:
        with pytest.raises(VideoWorkflowUnavailable):
            await registry.resolve_video_selector(
                scope,
                "wsl_fake_aaaaaaaa",
                workflow_version_id=workflow.id,
                model_id=requested_model,
                adapter_id="wad_fake_aaaaaaaa",
            )

    asyncio.run(exercise())


def test_local_profile_required_roles_are_checked_from_typed_runtime_evidence() -> None:
    selector = VideoWorkflowSelector(
        selector_id="wsl_local_required",
        workflow_version_id="wfv_local_required",
        render_profile_id="rpf_local_required",
        model_id="gmd_local_required",
        adapter_id="wad_local_wan_s2v_lipsync",
        capabilities=("text_to_video",),
        evidence={
            "local_video_adapter": {"required_binding_roles": ["reference_video", "reference_audio"]},
            "supported_binding_roles": ["reference_video", "reference_audio", "first_frame"],
        },
        verified=True,
    )
    payload = {
        "workflow_selection": {"stage_settings": [], "named_parameters": []},
        "asset_bindings": [{"role": "reference_video", "media_type": "video"}],
        "media_settings": {},
    }
    with pytest.raises(VideoValidationError, match="reference_audio"):
        _validate_selector_capability(selector, payload)


def test_local_runtime_role_projection_uses_published_connected_slots() -> None:
    runtime = {
        "supported_binding_roles": ["first_frame", "last_frame"],
        "required_binding_roles": ["first_frame"],
        "media_slots": {
            "first_frame": {"node_id": "first", "input_name": "image", "media_type": "image", "required": True},
            "last_frame": {"node_id": "last", "input_name": "image", "media_type": "image", "required": False},
        },
    }
    graph = {
        "first": {"class_type": "LoadImage", "inputs": {"image": "__studio_media__"}},
        "last": {"class_type": "LoadImage", "inputs": {"image": "__studio_media__"}},
    }
    roles, required, input_roles = _project_local_runtime_roles(
        runtime,
        graph,
        ("first_frame", "last_frame", "reference_audio"),
        get_local_video_adapter_spec("wad_local_truevision_i2v"),
    )
    assert roles == ["first_frame", "last_frame"]
    assert required == ["first_frame"]
    assert input_roles == [
        {"role": "first_frame", "media": "image", "required": True, "enabled": True, "verification": "verified", "capability": "local_video"},
        {"role": "last_frame", "media": "image", "required": False, "enabled": True, "verification": "verified", "capability": "local_video"},
    ]


def test_local_runtime_role_projection_rejects_disconnected_or_unpublished_slots() -> None:
    runtime = {
        "supported_binding_roles": ["first_frame", "reference_audio"],
        "required_binding_roles": ["first_frame"],
        "media_slots": {
            "first_frame": {"node_id": "first", "input_name": "image", "media_type": "image", "required": True},
            "reference_audio": {"node_id": "audio", "input_name": "audio", "media_type": "audio", "required": False},
        },
    }
    with pytest.raises(VideoWorkflowUnavailable, match="not published"):
        _project_local_runtime_roles(
            runtime,
            {"first": {"inputs": {"image": "__studio_media__"}}, "audio": {"inputs": {"audio": "__studio_media__"}}},
            ("first_frame",),
            get_local_video_adapter_spec("wad_local_truevision_i2v"),
        )
    runtime["supported_binding_roles"] = ["first_frame"]
    runtime["media_slots"] = {"first_frame": {"node_id": "missing", "input_name": "image", "media_type": "image", "required": True}}
    with pytest.raises(VideoWorkflowUnavailable, match="not connected"):
        _project_local_runtime_roles(runtime, {}, ("first_frame",), get_local_video_adapter_spec("wad_local_truevision_i2v"))


def _binding(asset_id: str, checksum: str, role: str, media_type: str) -> dict[str, Any]:
    label = "<Picture 1>" if role in {"first_frame", "last_frame", "reference_picture"} else "<Video 1>"
    return {
        "source_type": "asset",
        "source_id": asset_id,
        "source_checksum": checksum,
        "media_type": media_type,
        "role": role,
        "label": label,
    }


def _selection(selector: VideoWorkflowSelector) -> dict[str, Any]:
    return {
        "workflow_selector_id": selector.selector_id,
        "workflow_version_id": selector.workflow_version_id,
        "render_profile_id": selector.render_profile_id,
        "generation_model_id": selector.model_id,
        "adapter_id": selector.adapter_id,
        "pipeline_preset_id": None,
        "stage_settings": [],
        "named_parameters": [],
    }


def _manual_body(scope: ScopeContext, selector: VideoWorkflowSelector, bindings: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "purpose": "video_prompt",
        "mode": "manual",
        "prompt": "binding matrix",
        "workflow_selection": _selection(selector),
        "asset_bindings": bindings,
        "media_settings": {
            "duration_ms": 1000,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
            "poster": {"enabled": True, "mode": "first_frame"},
        },
        "idempotency_key": key,
    }


def test_fake_video_binding_rechecks_plan_apply_and_run_toctou() -> None:
    scope = _scope()
    app = create_app(scope=scope)
    service = app.state.studio.video_store
    core = app.state.studio.core_store
    image_id, video_id = "ast_matrix_image", "ast_matrix_video"
    image_checksum, video_checksum = "a" * 64, "b" * 64
    core.register_asset({"asset_id": image_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id, "checksum": image_checksum, "mime_type": "image/png"})
    core.register_asset({"asset_id": video_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id, "checksum": video_checksum, "mime_type": "video/mp4"})
    core.register_asset({"asset_id": "ast_matrix_foreign", "workspace_id": "wsp_foreign_aaaaaaaa", "project_id": "prj_foreign_aaaaaaaa", "checksum": image_checksum, "mime_type": "image/png"})
    selector = VideoWorkflowSelector(
        selector_id="wsl_matrix_i2v",
        workflow_version_id="wfv_aaaaaaaaaaaa",
        model_id="gmd_aaaaaaaaaaaa",
        adapter_id="wad_aaaaaaaaaaaa",
        render_profile_id="rpf_aaaaaaaaaaaa",
        capabilities=("image_to_video",),
        evidence={"supported_binding_roles": ["first_frame", "reference_picture"], "default_capability": "image_to_video"},
        verified=True,
    )
    service.workflow_registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")
    first = _binding(image_id, image_checksum, "first_frame", "image")
    picture = _binding(image_id, image_checksum, "reference_picture", "image")
    video = _binding(video_id, video_checksum, "reference_video", "video")

    async def exercise() -> None:
        # Plan-time source matrix: missing and cross-scope references are
        # opaque 404-equivalent domain failures; checksum/MIME drift is a
        # typed conflict/validation failure rather than an implicit allow.
        with pytest.raises(CoreNotFound):
            await service.create_plan(scope, _manual_body(scope, selector, [_binding("ast_matrix_missing", image_checksum, "first_frame", "image")], "matrix-plan-missing"), idempotency_key="matrix-plan-missing")
        with pytest.raises(CoreNotFound):
            await service.create_plan(scope, _manual_body(scope, selector, [_binding("ast_matrix_foreign", image_checksum, "first_frame", "image")], "matrix-plan-cross-scope"), idempotency_key="matrix-plan-cross-scope")
        with pytest.raises(IdempotencyConflict):
            await service.create_plan(scope, _manual_body(scope, selector, [_binding(image_id, "b" * 64, "first_frame", "image")], "matrix-plan-stale"), idempotency_key="matrix-plan-stale")
        with pytest.raises(VideoValidationError):
            await service.create_plan(scope, _manual_body(scope, selector, [_binding(video_id, video_checksum, "first_frame", "image")], "matrix-plan-mime"), idempotency_key="matrix-plan-mime")

        valid = await service.create_plan(scope, _manual_body(scope, selector, [first, picture], "matrix-toctou-plan"), idempotency_key="matrix-toctou-plan")
        preview = await service.preview_plan(scope, valid.video_plan_id, idempotency_key="matrix-toctou-preview")

        # Asset checksum replacement is rejected at Apply, not just Plan.
        core._assets[image_id]["checksum"] = "c" * 64
        with pytest.raises(IdempotencyConflict):
            await service.apply_preview(scope, preview.video_preview_id, idempotency_key="matrix-toctou-apply-stale", expected_preview_checksum=preview.preview_checksum)
        core._assets[image_id]["checksum"] = image_checksum

        # Keep the verified I2V profile but replace its slots in the immutable
        # preview/plan snapshots.  Both Apply and Run must fail closed.
        preview = await service.preview_plan(scope, valid.video_plan_id, idempotency_key="matrix-toctou-preview-2")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "")
        service.previews[(key, preview.video_preview_id)] = preview.model_copy(update={"asset_bindings": (VideoAssetBinding.model_validate(video),)})
        with pytest.raises(IdempotencyConflict):
            await service.apply_preview(scope, preview.video_preview_id, idempotency_key="matrix-toctou-apply-slot", expected_preview_checksum=preview.preview_checksum)

        preview = await service.preview_plan(scope, valid.video_plan_id, idempotency_key="matrix-toctou-preview-3")
        application = await service.apply_preview(scope, preview.video_preview_id, idempotency_key="matrix-toctou-apply-valid", expected_preview_checksum=preview.preview_checksum)
        service.plans[(key, valid.video_plan_id)] = valid.model_copy(update={"asset_bindings": (VideoAssetBinding.model_validate(video),)})
        with pytest.raises(IdempotencyConflict):
            await service.run_application(scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="matrix-toctou-run-slot")

    asyncio.run(exercise())
