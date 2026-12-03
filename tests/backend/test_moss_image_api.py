"""MOSSの既存project切替時seed契約をAPI route seamで検証する。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.moss_image_profiles import MOSS_IMAGE_ENGINE_ID, MOSS_SNAPREF_PROFILE
from generation_studio.qwen_image21_provider import QwenImage21Config
from generation_studio.security import AuthContext

from apps.api import main

WORKSPACE_ID = "wsp_moss_api_workspace"
CURRENT_PROJECT_ID = "prj_moss_api_current"
TARGET_PROJECT_ID = "prj_moss_api_target"
PRINCIPAL_ID = "prn_moss_api_owner"


def _scope(project_id: str, role: MembershipRole) -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_moss_api_session",
        workspace_id=WORKSPACE_ID,
        project_id=project_id,
        role=role,
    )


def test_snapref_history_restores_order_and_only_manifest_pinned_inputs() -> None:
    profile = MOSS_SNAPREF_PROFILE
    ids = ("ast_snapref_second", "ast_snapref_first")
    checksums = {ids[0]: "a" * 64, ids[1]: "b" * 64}
    selection = {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "image_model_selection_id": profile.selection_id,
        "settings": {"moss_ref_fidelity": 0.55, "moss_ref_weight_2": 0.75},
    }
    request = {
        "image_selection": selection,
        "input_asset_ids": list(ids),
        "input_asset_checksums": dict(checksums),
        "attachment_roles": dict.fromkeys(ids, "reference"),
    }
    run = SimpleNamespace(
        status="succeeded", purpose="image_generation", output_kind="image",
        run_id="run_snapref", manifest_id="man_snapref",
        workspace_id=WORKSPACE_ID, project_id=CURRENT_PROJECT_ID,
        input_asset_ids=ids, request_json=request,
    )
    manifest = {
        "scope": {"workspace_id": WORKSPACE_ID, "project_id": CURRENT_PROJECT_ID},
        "run_id": run.run_id, "manifest_id": run.manifest_id,
        "image_selection": selection, "input_asset_ids": ids,
        "input_asset_checksums": checksums,
    }
    snapshot = main._safe_image_generation_snapshot(run, manifest)
    assert snapshot.input_asset_ids == ids
    assert snapshot.input_asset_checksums == checksums
    assert snapshot.attachment_roles == dict.fromkeys(ids, "reference")
    assert snapshot.settings == selection["settings"]
    request["input_asset_checksums"][ids[0]] = "c" * 64
    assert main._safe_image_generation_snapshot(run, manifest).input_asset_ids is None


class _SwitchLifecycle:
    def __init__(self, switched: AuthContext) -> None:
        self.switched = switched
        self.current = switched

    async def switch_project(self, _session_id: str, _project_id: str) -> AuthContext:
        self.current = self.switched
        return self.current


class _ProjectStore:
    def __init__(self) -> None:
        self.created = False

    async def create_project(self, _scope: ScopeContext, _workspace_id: str, _label: str, *, idempotency_key: str) -> dict[str, str]:
        del idempotency_key
        self.created = True
        return {
            "project_id": "prj_moss_api_created",
            "workspace_id": WORKSPACE_ID,
            "label": "Created project",
            "created_at": "2026-10-18T00:00:00Z",
        }


@pytest.fixture
def switch_route(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, AuthContext, _SwitchLifecycle]:
    dummy_factory = object()
    monkeypatch.setattr(main, "create_engine", lambda _url: object())
    monkeypatch.setattr(main, "create_session_factory", lambda _engine: dummy_factory)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    switched = AuthContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_moss_api_session",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
        scope=_scope(TARGET_PROJECT_ID, MembershipRole.OWNER),
    )
    lifecycle = _SwitchLifecycle(switched)
    async def serenity_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> dict[str, Any]:
        del scope
        return {"verification": "unverified", "active": False}

    async def kaloscope_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del scope
        return ({"verification": "unverified", "active": False}, {"verification": "unverified", "active": False})

    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_serenity_workflow",
        serenity_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_kaloscope_workflow",
        kaloscope_seed,
    )
    app = main.create_app(
        database_url="postgresql+asyncpg://fixture/moss-api",
        auth_lifecycle=lifecycle,
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    route = next(route for route in app.routes if getattr(route, "path", None) == "/api/v1/session/project")
    return route.endpoint, app, switched, lifecycle


@pytest.mark.asyncio
async def test_owner_switch_seeds_existing_nondefault_project(
    switch_route: tuple[Any, Any, AuthContext, _SwitchLifecycle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint, app, switched, lifecycle = switch_route
    calls: list[ScopeContext] = []

    async def seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> dict[str, Any]:
        calls.append(scope)
        return {"verification": "unverified", "active": False}

    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        seed,
    )
    result = await endpoint(
        main.ProjectSwitchRequest(project_id=TARGET_PROJECT_ID),
        AuthContext(
            principal_id=PRINCIPAL_ID,
            session_id=switched.session_id,
            expires_at=switched.expires_at,
            scope=_scope(CURRENT_PROJECT_ID, MembershipRole.OWNER),
        ),
        app.state.studio,
    )

    assert result.scope.project_id == TARGET_PROJECT_ID
    assert lifecycle.current.scope.project_id == TARGET_PROJECT_ID
    assert result.warnings == ()
    assert [item.project_id for item in calls] == [TARGET_PROJECT_ID]
    assert calls[0].role is MembershipRole.OWNER


@pytest.mark.asyncio
async def test_editor_switch_does_not_mutate_workflow_registry(
    switch_route: tuple[Any, Any, AuthContext, _SwitchLifecycle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint, app, switched, _lifecycle = switch_route
    editor = switched.__class__(
        principal_id=PRINCIPAL_ID,
        session_id=switched.session_id,
        expires_at=switched.expires_at,
        scope=_scope(TARGET_PROJECT_ID, MembershipRole.EDITOR),
    )
    lifecycle = _SwitchLifecycle(editor)
    app.state.studio.auth_lifecycle = lifecycle
    calls: list[ScopeContext] = []

    async def seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> None:
        calls.append(scope)

    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        seed,
    )
    result = await endpoint(
        main.ProjectSwitchRequest(project_id=TARGET_PROJECT_ID),
        AuthContext(
            principal_id=PRINCIPAL_ID,
            session_id=switched.session_id,
            expires_at=switched.expires_at,
            scope=_scope(CURRENT_PROJECT_ID, MembershipRole.OWNER),
        ),
        app.state.studio,
    )

    assert result.scope.project_id == TARGET_PROJECT_ID
    assert calls == []


@pytest.mark.asyncio
async def test_switch_seed_failure_returns_committed_new_scope_with_degraded_warning(
    switch_route: tuple[Any, Any, AuthContext, _SwitchLifecycle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    endpoint, app, switched, lifecycle = switch_route

    should_fail = True

    async def fail_once(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> dict[str, Any]:
        nonlocal should_fail
        del scope
        if should_fail:
            should_fail = False
            raise RuntimeError("seed unavailable")
        return {"verification": "unverified", "active": False}

    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        fail_once,
    )
    result = await endpoint(
        main.ProjectSwitchRequest(project_id=TARGET_PROJECT_ID),
        AuthContext(
            principal_id=PRINCIPAL_ID,
            session_id=switched.session_id,
            expires_at=switched.expires_at,
            scope=_scope(CURRENT_PROJECT_ID, MembershipRole.OWNER),
        ),
        app.state.studio,
    )
    assert result.scope.project_id == TARGET_PROJECT_ID
    assert lifecycle.current.scope.project_id == TARGET_PROJECT_ID
    assert [item.code for item in result.warnings] == ["moss_image_workflow_seed_degraded"]

    recovered = await endpoint(
        main.ProjectSwitchRequest(project_id=TARGET_PROJECT_ID),
        AuthContext(
            principal_id=PRINCIPAL_ID,
            session_id=switched.session_id,
            expires_at=switched.expires_at,
            scope=_scope(TARGET_PROJECT_ID, MembershipRole.OWNER),
        ),
        app.state.studio,
    )
    assert recovered.scope.project_id == TARGET_PROJECT_ID
    assert recovered.warnings == ()


@pytest.mark.asyncio
async def test_startup_uses_auth_bootstrap_owner_alias_for_prompt_and_moss_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_factory = object()
    owner_id = "prn_moss_api_bootstrap_owner"
    monkeypatch.setattr(main, "create_engine", lambda _url: object())
    monkeypatch.setattr(main, "create_session_factory", lambda _engine: dummy_factory)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    monkeypatch.setenv("GENERATION_STUDIO_WORKSPACE_ID", WORKSPACE_ID)
    monkeypatch.setenv("GENERATION_STUDIO_PROJECT_ID", TARGET_PROJECT_ID)
    monkeypatch.setenv("GENERATION_STUDIO_BOOTSTRAP_OWNER_PRINCIPAL_ID", owner_id)
    monkeypatch.delenv("GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_PRINCIPAL_ID", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_WORKER_PRINCIPAL_ID", raising=False)
    monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", "true")

    prompt_calls: list[dict[str, Any]] = []
    seed_calls: list[ScopeContext] = []
    serenity_calls: list[ScopeContext] = []
    kaloscope_calls: list[ScopeContext] = []

    async def prompt_seed(_factory: Any, **kwargs: Any) -> dict[str, Any]:
        prompt_calls.append(kwargs)
        return {"noop": True}

    async def workflow_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> dict[str, Any]:
        seed_calls.append(scope)
        return {"verification": "unverified", "active": False}

    async def serenity_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> dict[str, Any]:
        serenity_calls.append(scope)
        return {"verification": "unverified", "active": False}

    async def kaloscope_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        kaloscope_calls.append(scope)
        return ({"verification": "unverified", "active": False}, {"verification": "unverified", "active": False})

    monkeypatch.setattr(
        "generation_studio.variation_program_provisioning.provision_builtin_prompt_programs",
        prompt_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        workflow_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_serenity_workflow",
        serenity_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_kaloscope_workflow",
        kaloscope_seed,
    )
    app = main.create_app(
        database_url="postgresql+asyncpg://fixture/moss-api-startup",
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    handler = next(
        handler
        for handler in app.router.on_startup
        if getattr(handler, "__name__", "") == "_provision_prompt_program_builtins"
    )
    await handler()

    assert prompt_calls[0]["principal_id"] == owner_id
    assert seed_calls[0].principal_id == owner_id
    assert seed_calls[0].role is MembershipRole.OWNER
    assert serenity_calls[0].principal_id == owner_id
    assert serenity_calls[0].role is MembershipRole.OWNER
    assert kaloscope_calls[0].principal_id == owner_id
    assert kaloscope_calls[0].role is MembershipRole.OWNER


@pytest.mark.asyncio
async def test_startup_moss_seed_failure_is_a_degraded_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy_factory = object()
    owner_id = "prn_moss_api_startup_warning"
    monkeypatch.setattr(main, "create_engine", lambda _url: object())
    monkeypatch.setattr(main, "create_session_factory", lambda _engine: dummy_factory)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    monkeypatch.setenv("GENERATION_STUDIO_WORKSPACE_ID", WORKSPACE_ID)
    monkeypatch.setenv("GENERATION_STUDIO_PROJECT_ID", TARGET_PROJECT_ID)
    monkeypatch.setenv("GENERATION_STUDIO_BOOTSTRAP_OWNER_PRINCIPAL_ID", owner_id)
    monkeypatch.delenv("GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_PRINCIPAL_ID", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_WORKER_PRINCIPAL_ID", raising=False)
    monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", "true")

    async def prompt_seed(_factory: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"noop": True}

    async def workflow_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> None:
        del scope
        raise RuntimeError("seed unavailable")

    async def serenity_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> None:
        del scope

    async def kaloscope_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del scope
        return ({"verification": "unverified", "active": False}, {"verification": "unverified", "active": False})

    monkeypatch.setattr(
        "generation_studio.variation_program_provisioning.provision_builtin_prompt_programs",
        prompt_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        workflow_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_serenity_workflow",
        serenity_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_kaloscope_workflow",
        kaloscope_seed,
    )
    app = main.create_app(
        database_url="postgresql+asyncpg://fixture/moss-api-startup-warning",
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    handler = next(
        handler
        for handler in app.router.on_startup
        if getattr(handler, "__name__", "") == "_provision_prompt_program_builtins"
    )

    await handler()

    assert app.state.studio.prompt_program_provisioning_status == {"noop": True}
    assert app.state.studio.image_workflow_provisioning_status == "degraded"
    assert app.state.studio.image_workflow_provisioning_error == (
        "server-owned MOSS-Image workflow provisioning unavailable"
    )
    health_route = next(route for route in app.routes if getattr(route, "path", None) == "/api/v1/health")
    health = await health_route.endpoint(app.state.studio)
    assert health.dependencies["moss_image_workflow"] == "degraded"


@pytest.mark.asyncio
async def test_project_create_moss_failure_returns_created_project_warning(
    switch_route: tuple[Any, Any, AuthContext, _SwitchLifecycle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _switch_endpoint, app, _switched, _lifecycle = switch_route
    project_store = _ProjectStore()
    app.state.studio.run_store = project_store
    endpoint = next(
        route
        for route in app.routes
        if getattr(route, "path", None) == "/api/v1/projects" and "POST" in (getattr(route, "methods", set()) or set())
    ).endpoint

    async def prompt_seed(_factory: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"noop": True}

    async def moss_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> None:
        del scope
        raise RuntimeError("seed unavailable")

    monkeypatch.setattr(
        "generation_studio.variation_program_provisioning.provision_builtin_prompt_programs",
        prompt_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        moss_seed,
    )
    result = await endpoint(
        main.ProjectCreateRequest(label="Created project", idempotency_key="project-moss-warning-001"),
        None,
        _scope(CURRENT_PROJECT_ID, MembershipRole.OWNER),
        app.state.studio,
    )

    assert project_store.created is True
    assert result.project_id == "prj_moss_api_created"
    assert [item.code for item in result.warnings] == ["moss_image_workflow_seed_degraded"]


@pytest.mark.asyncio
async def test_project_create_prompt_failure_keeps_existing_503_contract(
    switch_route: tuple[Any, Any, AuthContext, _SwitchLifecycle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _switch_endpoint, app, _switched, _lifecycle = switch_route
    project_store = _ProjectStore()
    app.state.studio.run_store = project_store
    endpoint = next(
        route
        for route in app.routes
        if getattr(route, "path", None) == "/api/v1/projects" and "POST" in (getattr(route, "methods", set()) or set())
    ).endpoint
    moss_calls: list[ScopeContext] = []

    async def prompt_seed(_factory: Any, **_kwargs: Any) -> None:
        raise RuntimeError("prompt seed unavailable")

    async def moss_seed(_registry: Any, *, scope: ScopeContext, **_kwargs: Any) -> None:
        moss_calls.append(scope)

    monkeypatch.setattr(
        "generation_studio.variation_program_provisioning.provision_builtin_prompt_programs",
        prompt_seed,
    )
    monkeypatch.setattr(
        "generation_studio.image_workflows.provision_builtin_moss_image_workflow",
        moss_seed,
    )
    with pytest.raises(main.HTTPException) as raised:
        await endpoint(
            main.ProjectCreateRequest(label="Created project", idempotency_key="project-prompt-failure-001"),
            None,
            _scope(CURRENT_PROJECT_ID, MembershipRole.OWNER),
            app.state.studio,
        )

    assert project_store.created is True
    assert raised.value.status_code == 503
    assert raised.value.detail == "project Prompt Program initialization is unavailable; retry with the same idempotency key"
    assert moss_calls == []
