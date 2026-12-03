"""Canvas I2VA transport through the existing Video lifecycle."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.models import VideoCapabilityRecord, VideoProfileRecord
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import (
    CanvasVideoLegacySettingsRejected,
    InMemoryVideoStore,
    InMemoryVideoWorkflowRegistry,
    PostgresVideoStore,
    PostgresVideoWorkflowRegistry,
    VideoValidationError,
    VideoWorkflowSelector,
    VideoWorkflowUnavailable,
    _canvas_video_media_settings,
)


@pytest.mark.asyncio
async def test_legacy_denoise_is_rejected_then_same_key_can_prepare_exactly_one_run() -> None:
    scope, selector = _scope(), _selector()
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    queue = InMemoryRunQueue()
    store = InMemoryVideoStore(queue, workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    settings = {**selector.evidence["defaults"], "denoise": 1.0}
    payload = {"idempotency_key": "canvas-video-branch:legacy-recovery:generate", "generation_settings": settings}
    with pytest.raises(CanvasVideoLegacySettingsRejected):
        await store.generate_canvas_branch(scope, _node(selector), payload)
    assert not store.plans and not store.jobs and not queue._runs
    normalized = {**payload, "generation_settings": {key: value for key, value in settings.items() if key != "denoise"}}
    job = await store.generate_canvas_branch(scope, _node(selector), normalized)
    replay = await store.generate_canvas_branch(scope, _node(selector), normalized)
    assert replay.run_id == job.run_id
    assert len(queue._runs) == len(store.jobs) == len(store.plans) == 1
    # 部分commit/結果不明の操作を新payloadへ変更する許可は出さない。
    with pytest.raises(VideoValidationError) as rejected:
        await store.generate_canvas_branch(scope, _node(selector), payload)
    assert not isinstance(rejected.value, CanvasVideoLegacySettingsRejected)
    assert len(queue._runs) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("settings", [{"denoise": 0.6}, {"denoise": True}, {"denoise": 1, "unsupported": 1}, {"denoise": 1, "frame_count": 39, "duration_ms": 5000, "fps": 24}])
async def test_other_unsupported_or_invalid_controls_never_allow_legacy_repair(settings: dict[str, Any]) -> None:
    scope, selector = _scope(), _selector()
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")
    queue = InMemoryRunQueue()
    store = InMemoryVideoStore(queue, workflow_registry=registry)
    with pytest.raises(VideoValidationError) as rejected:
        await store.generate_canvas_branch(scope, _node(selector), {"idempotency_key": "legacy-other-rejected", "generation_settings": settings})
    assert not isinstance(rejected.value, CanvasVideoLegacySettingsRejected)
    assert not store.plans and not queue._runs


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked_table", [None, "video_plans", "video_previews", "video_applications", "video_jobs", "runs", "idempotency_keys"])
async def test_durable_legacy_repair_checks_every_lifecycle_and_run_reservation(blocked_table: str | None) -> None:
    scope = _scope()
    visited: list[str] = []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def scalar(self, query):
            table = query.get_final_froms()[0].name
            visited.append(table)
            parameters = query.compile().params
            assert scope.principal_id in parameters.values()
            assert scope.workspace_id in parameters.values()
            assert scope.project_id in parameters.values()
            assert any(str(value).startswith("legacy-durable-check:") for value in parameters.values())
            return "existing-receipt" if table == blocked_table else None

    store = PostgresVideoStore(Session, InMemoryRunQueue())
    assert await store._canvas_video_lifecycle_absent(scope, "legacy-durable-check") is (blocked_table is None)
    if blocked_table is None:
        assert visited == ["video_plans", "video_previews", "video_applications", "video_jobs", "runs", "idempotency_keys"]


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _selector(*, native_h3: bool = True) -> VideoWorkflowSelector:
    return VideoWorkflowSelector(
        selector_id="wsl_h3_i2va_test",
        workflow_version_id="wfv_h3_i2va_test",
        model_id="gmd_h3_i2va_test",
        adapter_id="wad_h3_i2va_test",
        render_profile_id="rpf_h3_i2va_test",
        capabilities=("image_to_video",),
        evidence={
            "native_h3": native_h3,
            "h3_mode": "I2VA",
            "default_capability": "image_to_video",
            "supported_binding_roles": ["first_frame"],
            "supported_codecs": ["h264"],
            "supports_audio": True,
            "supports_poster": True,
            "defaults": {
                "duration_ms": 1625,
                "frame_count": 39,
                "width": 768,
                "height": 768,
                "fps": 24,
                "codec": "h264",
                "audio": True,
                "poster_enabled": True,
            },
        },
        verified=True,
    )


def _node(selector: VideoWorkflowSelector) -> dict[str, Any]:
    return {
        "node_id": "cvn_h3_video_test",
        "kind": "video",
        "title": "Animate source",
        "instruction": "Animate the source image gently.",
        "execution": {
            "kind": "video",
            "workflow_selector_id": selector.selector_id,
            "workflow_version_id": selector.workflow_version_id,
        },
        "payload": {
            "branch_operation": "video_i2va",
            "branch_source_binding": {
                "source_type": "asset",
                "source_id": "ast_h3_i2va_test",
                "source_checksum": "a" * 64,
                "media_type": "image",
                "role": "first_frame",
                "label": "<Picture 1>",
            },
        },
    }


@pytest.mark.asyncio
async def test_canvas_branch_request_contains_i2va_and_both_binding_envelopes() -> None:
    scope = _scope()
    selector = _selector()
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    queue = InMemoryRunQueue()
    store = InMemoryVideoStore(queue, workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    node = _node(selector)
    node["payload"]["branch_source_binding"]["label"] = "Selected output"

    job = await store.generate_canvas_branch(
        scope,
        node,
        {
            "idempotency_key": "canvas-h3-branch-test",
            "request": "Use the edited motion instruction.",
            "generation_settings": {"duration_ms": 5167, "fps": 24, "codec": "h264", "audio": True},
        },
    )
    run = await queue.get_run(scope, job.run_id)
    binding = {**node["payload"]["branch_source_binding"], "label": "<Picture 1>"}
    assert run.request_json["h3_mode"] == "I2VA"
    assert run.request_json["prompt"] == "Use the edited motion instruction."
    assert run.request_json["media_settings"]["duration_ms"] == 5167
    assert run.request_json["media_settings"]["width"] == 768
    assert run.request_json["media_settings"]["height"] == 768
    assert run.request_json["asset_bindings"] == [binding]
    assert run.request_json["input_bindings"] == [binding]

    replay = await store.generate_canvas_branch(
        scope,
        node,
        {
            "idempotency_key": "canvas-h3-branch-test",
            "request": "Use the edited motion instruction.",
            "generation_settings": {"duration_ms": 5167, "fps": 24, "codec": "h264", "audio": True},
        },
    )
    assert replay.video_job_id == job.video_job_id
    assert len(queue._runs) == 1


@pytest.mark.asyncio
async def test_canvas_branch_rejects_unverified_native_h3_evidence() -> None:
    scope = _scope()
    selector = _selector(native_h3=False)
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    with pytest.raises(VideoWorkflowUnavailable):
        await store.generate_canvas_branch(scope, _node(selector), {"idempotency_key": "canvas-h3-unverified-test"})


@pytest.mark.asyncio
async def test_canvas_branch_requires_source_pin_and_preserves_output_version_type() -> None:
    scope = _scope()
    selector = _selector()
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    missing_pin = _node(selector)
    del missing_pin["payload"]["branch_source_binding"]
    with pytest.raises(VideoValidationError, match="source binding"):
        await store.generate_canvas_branch(scope, missing_pin, {"idempotency_key": "canvas-h3-missing-pin"})

    output_node = _node(selector)
    output_node["payload"]["branch_source_binding"] = {
        **output_node["payload"]["branch_source_binding"],
        "source_type": "output_version",
        "source_id": "outv_h3_i2va_test",
    }
    job = await store.generate_canvas_branch(scope, output_node, {"idempotency_key": "canvas-h3-output-version"})
    run = await store.queue.get_run(scope, job.run_id)
    assert run.request_json["asset_bindings"][0]["source_type"] == "output_version"
    assert run.request_json["asset_bindings"][0]["source_id"] == "outv_h3_i2va_test"


@pytest.mark.asyncio
@pytest.mark.parametrize("evidence_mode", ["FL2VA", "T2VA"])
async def test_canvas_branch_rejects_unavailable_or_mismatched_mode_evidence(evidence_mode: str) -> None:
    scope = _scope()
    selector = _selector().model_copy(update={"evidence": {**_selector().evidence, "h3_mode": evidence_mode}})
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    with pytest.raises(VideoWorkflowUnavailable, match="FL2VA|match verified selector evidence"):
        await store.generate_canvas_branch(scope, _node(selector), {"idempotency_key": f"canvas-h3-mode-{evidence_mode.lower()}"})


@pytest.mark.asyncio
async def test_canvas_branch_rejects_conflicting_duration_and_frame_count() -> None:
    scope = _scope()
    selector = _selector()
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_asset(_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        return {item["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"} for item in bindings}

    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, asset_metadata_resolver=resolve_asset)
    with pytest.raises(VideoValidationError, match="inconsistent"):
        await store.generate_canvas_branch(
            scope,
            _node(selector),
            {
                "idempotency_key": "canvas-h3-frame-conflict-test",
                "generation_settings": {"duration_ms": 5000, "frame_count": 39, "fps": 24},
            },
        )


def test_runtime_i2va_registry_shape_supplies_verified_media_defaults() -> None:
    """Mirror the read-only provisioned profile/capability evidence shape."""

    selector = VideoWorkflowSelector(
        selector_id="wsl_h3_i2va_20260906",
        workflow_version_id="wfv_FZo_Q14eFtbCXL8K9qwy8aYv",
        model_id="gmd_h3_t2va_20260906",
        adapter_id="wad_h3_native_20260906",
        render_profile_id="rpf_Q-eMGRuoDDhTMGWj7jyglO2_",
        capabilities=("image_to_video",),
        evidence={
            "source": "postgres_workflow_registry",
            "profile_id": "vpf_h3_i2va_20260906",
            "video_profile_id": "vpf_h3_i2va_20260906",
            "workflow_selector_id": "wsl_h3_i2va_20260906",
            "workflow_version_id": "wfv_FZo_Q14eFtbCXL8K9qwy8aYv",
            "render_profile_id": "rpf_Q-eMGRuoDDhTMGWj7jyglO2_",
            "generation_model_id": "gmd_h3_t2va_20260906",
            "adapter_id": "wad_h3_native_20260906",
            "workflow_immutable": True,
            "native_h3": True,
            "h3_mode": "I2VA",
            "capabilities": ["image_to_video"],
            "capability_ids": ["vcap_h3_i2va_20260906_01"],
            "supported_binding_roles": ["first_frame"],
            "supported_codecs": ["h264"],
            "supports_audio": True,
            "supports_poster": True,
            "defaults": {
                "duration_ms": 1625,
                "frame_count": 39,
                "width": 768,
                "height": 768,
                "fps": 24,
                "codec": "h264",
                "audio": True,
                "poster_enabled": True,
            },
        },
        verified=True,
    )
    settings = _canvas_video_media_settings(
        selector,
        {},
        {"generation_settings": {"duration_ms": 5000, "fps": 24, "codec": "h264", "audio": True}},
    )
    assert settings.duration_ms == 5000
    assert settings.fps == 24
    assert (settings.width, settings.height) == (768, 768)
    assert settings.codec == "h264"
    assert settings.audio.enabled is True


class _Rows:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows

    def all(self) -> list[Any]:
        return list(self.rows)


class _ProfileSession:
    def __init__(self, workflow: Any, profiles: list[Any], capabilities: list[Any]) -> None:
        self.workflow = workflow
        self.profiles = profiles
        self.capabilities = capabilities

    async def scalar(self, _query: Any) -> Any:
        return self.workflow

    async def scalars(self, query: Any) -> _Rows:
        entity = query.column_descriptions[0].get("entity")
        if entity is VideoProfileRecord:
            return _Rows(self.profiles)
        if entity is VideoCapabilityRecord:
            return _Rows(self.capabilities)
        raise AssertionError(f"unexpected profile query entity: {entity!r}")


class _ProfileSessionFactory:
    def __init__(self, session: _ProfileSession) -> None:
        self.session = session

    def __call__(self) -> _ProfileSessionFactory:
        return self

    async def __aenter__(self) -> _ProfileSession:
        return self.session

    async def __aexit__(self, *_args: object) -> bool:
        return False


@pytest.mark.asyncio
async def test_profile_projection_does_not_borrow_i2va_evidence_for_unverified_profile() -> None:
    scope = _scope()
    workflow = SimpleNamespace(
        id="wfv_h3_i2va_test",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        immutable=True,
        compiled_graph_json={
            "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"width": 768, "height": 768, "length": 39}}
        },
    )
    verified = SimpleNamespace(
        id="vpf_h3_i2va_test",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        label="Verified I2VA",
        purpose="video_prompt",
        workflow_selector_id="wsl_h3_i2va_test",
        workflow_version_id=workflow.id,
        render_profile_id="rpf_h3_i2va_test",
        generation_model_ids_json=["gmd_h3_i2va_test"],
        adapter_ids_json=["wad_h3_i2va_test"],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame"],
        supported_codecs_json=["h264"],
        supports_audio=True,
        supports_poster=True,
        verification="verified",
        enabled=True,
        created_at="2026-09-06T00:00:00Z",
    )
    unverified = SimpleNamespace(**{**verified.__dict__, "id": "vpf_h3_fl2va_bad", "label": "Unverified FL2VA", "workflow_selector_id": "wsl_h3_fl2va_bad", "supported_binding_roles_json": ["last_frame"], "verification": "unverified", "enabled": False})
    capability = SimpleNamespace(
        id="vcap_h3_i2va_test",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        name="image_to_video",
        label="Image to Video",
        kind="feature",
        enabled=True,
        verification="verified",
        workflow_selector_ids_json=[verified.workflow_selector_id],
        workflow_version_ids_json=[workflow.id],
        render_profile_ids_json=[verified.render_profile_id],
        generation_model_ids_json=list(verified.generation_model_ids_json),
        adapter_ids_json=list(verified.adapter_ids_json),
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame"],
    )
    registry = PostgresVideoWorkflowRegistry(_ProfileSessionFactory(_ProfileSession(workflow, [verified, unverified], [capability])))
    rows, _ = await registry.list_profiles(scope)
    by_id = {row["video_profile_id"]: row for row in rows}
    assert by_id[verified.id]["mode"] == "I2VA"
    assert by_id[verified.id]["native_h3"] is True
    assert by_id[verified.id]["capability_ids"] == [capability.id]
    assert by_id[verified.id]["defaults"]["frame_count"] == 39
    for key in ("mode", "native_h3", "capability_ids", "defaults"):
        assert key not in by_id[unverified.id]
