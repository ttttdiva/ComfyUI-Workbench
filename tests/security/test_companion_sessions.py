"""合成DBだけで限定sessionの実HTTP境界・既存rotationを検証する。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from generation_studio.auth_lifecycle import RefreshReuseDetected
from generation_studio.auth_postgres import PostgresAuthLifecycle
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.companion_sessions import (
    ALLOWED_OPERATIONS,
    CONTRACT_VERSION,
    CONTRACT_VERSION_CANCEL,
    OPERATIONS_BY_VERSION,
    CompanionIssueRequest,
    CompanionRefreshRequest,
    CompanionSessionService,
)
from generation_studio.domain import InvalidTransition, MembershipRole, RunStatus, opaque_id
from generation_studio.models import (
    Asset,
    Base,
    CompanionConnection,
    CompanionSessionBinding,
    ExecutionManifest,
    Output,
    OutputVersion,
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    RunEvent,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.preset import InMemoryPresetStore
from generation_studio.preset_postgres import PostgresPresetStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunStore
from generation_studio.security import AuthenticationError, TokenService
from generation_studio.storage import CasStorage
from PIL import Image
from sqlalchemy import JSON, CheckConstraint, ForeignKeyConstraint, MetaData, event, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.main import create_app

PRINCIPAL = "prn_companion_synthetic"
OWNER = "prn_owner_synthetic"
WORKSPACE = "wsp_companion_synthetic"
PROJECT = "prj_companion_synthetic"
CONNECTION = "cnx_companion_synthetic"
PROOF = "synthetic_connection_proof_not_a_real_credential"
ROOT = "/api/v1/external/companion-sessions"
TABLES = (
    "principals", "workspaces", "projects", "workspace_memberships", "project_memberships",
    "refresh_token_families", "sessions", "refresh_token_records", "companion_connections", "companion_session_bindings",
)


def metadata(sqlite: bool, extra_tables: tuple[str, ...] = ()) -> MetaData:
    result = MetaData()
    for name in (*TABLES, *extra_tables):
        table = Base.metadata.tables[name].to_metadata(result)
        if sqlite:
            for constraint in list(table.constraints):
                if isinstance(constraint, CheckConstraint):
                    table.constraints.remove(constraint)
            for column in table.columns:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
    return result


def issue_body(**changes):
    return {"contract_version": CONTRACT_VERSION, "client_id": "cinegraph", "connection_id": CONNECTION,
            "grant_type": "connection_credential", "connection_proof": PROOF, **changes}


def refresh_body(token, **changes):
    return {"contract_version": CONTRACT_VERSION, "client_id": "cinegraph", "connection_id": CONNECTION,
            "refresh_token": token, **changes}


@pytest.fixture
async def boundary(tmp_path):
    url = os.environ.get("COMPANION_SYNTHETIC_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    parsed = make_url(url)
    sqlite = parsed.get_backend_name() == "sqlite"
    if not sqlite:
        # operator DBへfixtureのdrop/createを実行できないよう固定する。
        assert parsed.host == "127.0.0.1" and parsed.port == 56739 and parsed.database == "companion_synthetic"
    engine = create_async_engine(url)
    if sqlite:
        @event.listens_for(engine.sync_engine, "connect")
        def foreign_keys(conn, _record):
            conn.execute("PRAGMA foreign_keys=ON")
    tables = metadata(sqlite)
    async with engine.begin() as db:
        await db.run_sync(tables.drop_all)
        await db.run_sync(tables.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    tokens = TokenService("synthetic_companion_test_pepper")
    lifecycle = PostgresAuthLifecycle(factory, tokens)
    service = CompanionSessionService(lifecycle)
    async with factory() as db:
        db.add_all([Principal(id=PRINCIPAL, display_name="合成CineGraph", principal_type="service"),
                    Principal(id=OWNER, display_name="合成Owner"), Workspace(id=WORKSPACE, name="合成接続")])
        await db.flush()
        db.add(Project(id=PROJECT, workspace_id=WORKSPACE, name="合成接続"))
        db.add_all([WorkspaceMembership(principal_id=p, workspace_id=WORKSPACE, role=r) for p, r in
                    [(PRINCIPAL, "worker"), (OWNER, "owner")]])
        await db.flush()
        db.add_all([ProjectMembership(principal_id=p, workspace_id=WORKSPACE, project_id=PROJECT, role=r) for p, r in
                    [(PRINCIPAL, "worker"), (OWNER, "owner")]])
        await db.commit()
    owner = await lifecycle.issue(OWNER, WORKSPACE, PROJECT)
    scope = (await lifecycle.authenticate_access(owner.access_token)).scope
    presets, queue = InMemoryPresetStore(), InMemoryRunQueue()
    app = create_app(auth_lifecycle=lifecycle, auth_resolver=lifecycle, companion_sessions=service,
                     queue=queue, preset_store=presets, storage=CasStorage(tmp_path / "cas"),
                     adapter=FakeComfyAdapter(checkpoint_names=("test-model.safetensors",),
                         extra_node_classes=("LoadImage", "ImageToMask", "VAEEncode", "SetLatentNoiseMask", "ImageCompositeMasked")),
                     bootstrap_authenticator=lambda _proof: OWNER)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://synthetic")
    catalog = await client.get("/api/v1/image-generation/catalog", headers={"Authorization": "Bearer " + owner.access_token})
    selection = next(item for item in catalog.json()["selections"] if item["executor_kind"] == "comfy")
    # 実接続と同じく、許可Presetの所有者は専用service principalとは別にする。
    creator = scope
    preset = presets.create(creator, {"name": "合成接続専用Preset", "prompt": {"positive": "synthetic"},
                            "model_family": "image", "model_id": selection["image_model_selection_id"],
                            "generation_settings": {"steps": 2, "width": 512, "height": 512, "seed": 42}})
    async with factory() as db:
        db.add(CompanionConnection(id=CONNECTION, client_id="cinegraph", principal_id=PRINCIPAL,
               workspace_id=WORKSPACE, project_id=PROJECT, proof_hash=service.proof_digest(PROOF),
               preset_pins={preset.preset_id: preset.revision_id}, expires_at=datetime.now(UTC) + timedelta(days=2)))
        await db.commit()
    try:
        yield SimpleNamespace(client=client, app=app, factory=factory, lifecycle=lifecycle, service=service,
                              tokens=tokens, owner=owner, scope=scope, queue=queue, presets=presets, preset=preset, sqlite=sqlite)
    finally:
        await client.aclose()
        await engine.dispose()


async def issued(b):
    response = await b.client.post(ROOT, json=issue_body())
    assert response.status_code == 201, response.text
    payload = response.json()
    assert response.headers["cache-control"] == "no-store"
    return payload


def bearer(payload):
    return {"Authorization": "Bearer " + payload["access_token"]}


@pytest.mark.asyncio
async def test_issue_wire_is_fixed_and_persistence_is_hash_only(boundary, caplog):
    b = boundary
    value = await issued(b)
    assert value["contract_version"] == CONTRACT_VERSION
    assert value["session"]["role"] == "worker"
    assert value["session"]["connection_id"] == CONNECTION
    assert value["session"]["principal_id"] == PRINCIPAL
    assert value["session"]["allowed_operations"] == list(ALLOWED_OPERATIONS)
    async with b.factory() as db:
        conn = await db.get(CompanionConnection, CONNECTION)
        binding = await db.get(CompanionSessionBinding, value["session"]["family_id"])
        assert conn.proof_hash != PROOF and len(conn.proof_hash) == 64
        assert binding.connection_id == CONNECTION
        # 0060時点のv1 digestを固定し、0061後にも既存bindingが有効なことを保証する。
        expiry = conn.expires_at.replace(tzinfo=UTC) if conn.expires_at.tzinfo is None else conn.expires_at.astimezone(UTC)
        legacy_fields = [conn.id, conn.client_id, conn.principal_id, conn.workspace_id, conn.project_id,
                         conn.proof_hash, conn.credential_version, expiry.isoformat(), conn.preset_pins]
        assert binding.connection_fingerprint == hashlib.sha256(json.dumps(legacy_fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for name in TABLES:
            rows = (await db.execute(select(Base.metadata.tables[name]))).all()
            snapshot = repr(rows)
            assert PROOF not in snapshot and value["access_token"] not in snapshot and value["refresh_token"] not in snapshot
    assert PROOF not in repr(CompanionIssueRequest(**issue_body()))
    assert value["refresh_token"] not in repr(CompanionRefreshRequest(**refresh_body(value["refresh_token"])))
    assert PROOF not in caplog.text and value["access_token"] not in caplog.text and value["refresh_token"] not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"client_id": "other"}, {"workspace_id": WORKSPACE}, {"role": "owner"},
    {"allowed_operations": ["admin"]}, {"contract_version": "unknown"}, {"connection_proof": 123},
    {"connection_proof": "bad"}, {"connection_id": "cnx_unknown_synthetic"}, {"connection_proof": "x" * 40}])
async def test_untrusted_issue_is_rejected_without_session_or_secret_echo(boundary, change):
    response = await boundary.client.post(ROOT, json=issue_body(**change))
    assert response.status_code in {401, 422}
    assert PROOF not in response.text and "x" * 40 not in response.text
    async with boundary.factory() as db:
        assert not (await db.scalars(select(CompanionSessionBinding))).all()


@pytest.mark.asyncio
async def test_restart_rotation_and_reuse_revokes_same_canonical_family(boundary):
    b = boundary
    value = await issued(b)
    # 新serviceと既存DBだけで再起動後のrotationを行う。
    restarted = CompanionSessionService(PostgresAuthLifecycle(b.factory, b.tokens))
    rotated, grant = await restarted.refresh(CompanionRefreshRequest(**refresh_body(value["refresh_token"])))
    assert grant.connection_id == CONNECTION and rotated.family_id == value["session"]["family_id"]
    with pytest.raises(RefreshReuseDetected):
        await restarted.refresh(CompanionRefreshRequest(**refresh_body(value["refresh_token"])))
    with pytest.raises(AuthenticationError):
        await b.lifecycle.authenticate_access(rotated.access_token)
    async with b.factory() as db:
        family = await db.get(RefreshTokenFamily, rotated.family_id)
        assert family.revoked_at is not None


@pytest.mark.asyncio
async def test_ordinary_auth_and_companion_refresh_cannot_be_confused(boundary):
    b = boundary
    value = await issued(b)
    ordinary = await b.client.post("/api/v1/auth/refresh", json={"schema_version": "1.0", "refresh_token": value["refresh_token"]})
    assert ordinary.status_code == 401
    wrong = await b.client.post(ROOT + "/refresh", json=refresh_body(b.owner.refresh_token))
    assert wrong.status_code == 401
    right = await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"]))
    assert right.status_code == 200
    owner_rotated = await b.client.post("/api/v1/auth/refresh", json={"schema_version": "1.0", "refresh_token": b.owner.refresh_token})
    assert owner_rotated.status_code == 200
    # 専用principalに普通のsessionを発行してもallowlistを迂回できない。
    unbound = await b.lifecycle.issue(PRINCIPAL, WORKSPACE, PROJECT)
    forbidden = await b.client.get("/api/v1/jobs", headers={"Authorization": "Bearer " + unbound.access_token})
    assert forbidden.status_code == 401


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["revoke", "expire", "proof", "version", "contract", "preset", "membership", "principal", "project"])
async def test_connection_changes_invalidate_access_and_refresh(boundary, mutation):
    b = boundary
    value = await issued(b)
    async with b.factory() as db:
        conn = await db.get(CompanionConnection, CONNECTION)
        if mutation == "revoke": conn.revoked_at = datetime.now(UTC)
        elif mutation == "expire": conn.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        elif mutation == "proof": conn.proof_hash = "0" * 64
        elif mutation == "version": conn.credential_version += 1
        elif mutation == "contract": conn.contract_version = CONTRACT_VERSION_CANCEL
        elif mutation == "preset": conn.preset_pins = {"pst_other_synthetic": "psr_other_synthetic"}
        elif mutation == "membership":
            (await db.get(ProjectMembership, (PRINCIPAL, WORKSPACE, PROJECT))).role = "editor"
        elif mutation == "principal": (await db.get(Principal, PRINCIPAL)).disabled = True
        elif mutation == "project":
            other_project = "prj_other_synthetic"
            db.add(Project(id=other_project, workspace_id=WORKSPACE, name="合成別project"))
            await db.flush()
            db.add(ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=other_project, role="worker"))
            await db.flush()
            conn.project_id = other_project
        await db.commit()
    assert (await b.client.get("/api/v1/auth/session", headers=bearer(value))).status_code == 401
    assert (await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"]))).status_code == 401


@pytest.mark.asyncio
async def test_grant_expiry_caps_both_canonical_tokens(boundary):
    b = boundary
    expiry = datetime.now(UTC) + timedelta(seconds=60)
    async with b.factory() as db:
        (await db.get(CompanionConnection, CONNECTION)).expires_at = expiry
        await db.commit()
    value = await issued(b)
    assert datetime.fromisoformat(value["session"]["access_expires_at"]) == expiry
    assert datetime.fromisoformat(value["session"]["refresh_expires_at"]) == expiry
    b.lifecycle.clock = lambda: expiry + timedelta(seconds=1)
    assert (await b.client.get("/api/v1/auth/session", headers=bearer(value))).status_code == 401


@pytest.mark.asyncio
async def test_issue_failed_proof_limit_survives_restart(boundary):
    b = boundary
    b.service.rate_limit = 2
    for _ in range(2):
        assert (await b.client.post(ROOT, json=issue_body(connection_proof="x" * 40))).status_code == 401
    b.app.state.studio.companion_sessions = CompanionSessionService(b.lifecycle, rate_limit=2)
    limited = await b.client.post(ROOT, json=issue_body())
    assert limited.status_code == 429 and limited.headers["retry-after"] == "60"
    async with b.factory() as db:
        (await db.get(CompanionConnection, CONNECTION)).rate_window_at = datetime.now(UTC) - timedelta(minutes=2)
        await db.commit()
    assert (await b.client.post(ROOT, json=issue_body())).status_code == 201


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path", [("GET", "/api/v1/jobs"), ("GET", "/api/v1/execution/backends"),
    ("GET", "/api/v1/projects"), ("GET", "/api/v1/presets"), ("GET", "/api/v1/provider-settings"),
    ("POST", "/api/v1/image-generations"), ("POST", "/api/v1/session/project"),
    ("POST", "/api/v1/assets"), ("GET", "/api/v1/canvases"), ("POST", "/api/v1/auth/revoke-family")])
async def test_allowlist_denies_all_other_authenticated_routes(boundary, method, path):
    response = await boundary.client.request(method, path, headers=bearer(await issued(boundary)), json={})
    assert response.status_code in {403, 404}, response.text
    assert not boundary.queue._runs


@pytest.mark.asyncio
async def test_allowlisted_upload_preflight_submit_poll_and_same_run_restart(boundary):
    b = boundary
    value = await issued(b)
    headers = bearer(value)
    out = io.BytesIO()
    Image.new("RGB", (64, 64), "cyan").save(out, format="PNG")
    upload = await b.client.post("/api/v1/assets/upload?filename=synthetic.png", content=out.getvalue(),
                                 headers={**headers, "Content-Type": "image/png"})
    assert upload.status_code == 201, upload.text
    asset_id = upload.json()["asset_id"]
    assert (await b.client.get(f"/api/v1/assets/{asset_id}/content", headers=headers)).content == out.getvalue()
    catalog = await b.client.get("/api/v1/external/presets", headers=headers)
    assert [x["preset_id"] for x in catalog.json()["items"]] == [b.preset.preset_id]
    payload = {"preset": {"preset_id": b.preset.preset_id, "revision_policy": "pinned", "preset_revision_id": b.preset.revision_id},
               "provenance": {"origin_system": "cinegraph"}, "idempotency_key": "cinegraph:synthetic:bridge01"}
    assert (await b.client.post("/api/v1/external/image-generations/preflight", json=payload, headers=headers)).status_code == 200
    assert not b.queue._runs
    submit = await b.client.post("/api/v1/external/image-generations", json=payload, headers=headers)
    assert submit.status_code == 202, submit.text
    run_id = submit.json()["run_id"]
    assert b.queue._runs[run_id].principal_id == PRINCIPAL
    other = await b.queue.create_run(b.scope, b.queue._runs[run_id].request_json, idempotency_key="synthetic:other:run")
    assert (await b.client.get(f"/api/v1/external/image-generations/{other.run.run_id}", headers=headers)).status_code == 404
    new_value = await issued(b)
    b.app.state.studio.companion_sessions = CompanionSessionService(PostgresAuthLifecycle(b.factory, b.tokens))
    assert (await b.client.get(f"/api/v1/external/image-generations/{run_id}", headers=bearer(new_value))).status_code == 200
    replay = await b.client.post("/api/v1/external/image-generations", json=payload, headers=bearer(new_value))
    assert replay.json()["run_id"] == run_id and len(b.queue._runs) == 2
    for bad in [{"preset_id": b.preset.preset_id}, {"preset_id": "pst_other_synthetic", "revision_policy": "pinned", "preset_revision_id": b.preset.revision_id}]:
        assert (await b.client.post("/api/v1/external/image-generations", json={**payload, "preset": bad}, headers=headers)).status_code == 404
    assert len(b.queue._runs) == 2
    context = await b.lifecycle.resolve("Bearer " + value["access_token"])
    assert context.scope.role == MembershipRole.WORKER and not context.scope.can_write()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["reference", "mask"])
@pytest.mark.parametrize("durable_preset", [False, True])
async def test_foreign_owned_granted_preset_keeps_worker_read_and_editor_write(
    boundary,
    monkeypatch,
    mode,
    durable_preset,
):
    b = boundary
    if mode == "reference":
        # 参照を実対応する既存remoteモデル契約を合成queueで使う。providerは呼ばない。
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-only-not-a-real-token")
        catalog = await b.client.get(
            "/api/v1/image-generation/catalog",
            headers={"Authorization": "Bearer " + b.owner.access_token},
        )
        selection = next(
            item
            for item in catalog.json()["selections"]
            if item["executor_kind"] == "remote_image"
            and item["available"]
            and item["provider_family"] == "chatgpt"
            and item["transport"] == "api"
        )
        b.preset = b.presets.create(
            b.scope,
            {
                "name": "別所有者の合成参照Preset",
                "prompt": {"positive": "synthetic"},
                "model_family": "image",
                "model_id": selection["image_model_selection_id"],
            },
        )
        async with b.factory() as db:
            (await db.get(CompanionConnection, CONNECTION)).preset_pins = {
                b.preset.preset_id: b.preset.revision_id
            }
            await db.commit()
    if durable_preset:
        # productionのPreset adapterも合成DBで通す。SQLite時はJSONB/checkだけを置換する。
        tables = metadata(b.sqlite, ("assets", "presets", "preset_revisions"))
        async with b.factory.kw["bind"].begin() as db:
            await db.run_sync(tables.create_all)
        original = b.preset
        b.presets = PostgresPresetStore(b.factory)
        b.preset = await b.presets.create(
            b.scope,
            {
                "name": original.name,
                "prompt": original.prompt,
                "model_family": original.model_family,
                "model_id": original.model_id,
                "generation_settings": original.generation_settings,
            },
        )
        b.app.state.studio.preset_store = b.presets
        async with b.factory() as db:
            (await db.get(CompanionConnection, CONNECTION)).preset_pins = {
                b.preset.preset_id: b.preset.revision_id
            }
            await db.commit()
    assert b.preset.owner_principal_id == OWNER != PRINCIPAL
    value = await issued(b)
    headers = bearer(value)
    read_scopes, write_scopes = [], []
    original_get = b.presets.get_revision_by_id
    original_create = b.queue.create_run

    def read_preset(current, *args, **kwargs):
        read_scopes.append(current)
        return original_get(current, *args, **kwargs)

    async def write_run(current, *args, **kwargs):
        write_scopes.append(current)
        return await original_create(current, *args, **kwargs)

    monkeypatch.setattr(b.presets, "get_revision_by_id", read_preset)
    monkeypatch.setattr(b.queue, "create_run", write_run)

    async def upload(color):
        out = io.BytesIO()
        Image.new("RGB", (512, 512), color).save(out, format="PNG")
        result = await b.client.post(
            "/api/v1/assets/upload?filename=synthetic.png",
            content=out.getvalue(),
            headers={**headers, "Content-Type": "image/png"},
        )
        assert result.status_code == 201, result.text
        return result.json()

    source = await upload("cyan")
    semantics = {
        "input_asset_ids": [source["asset_id"]],
        "width": 512,
        "height": 512,
        "seed": 42,
        "batch_size": 1,
        "reference_frames": [
            {
                "input_asset_id": source["asset_id"],
                "role": "source",
                "provenance": {
                    "project_id": "synthetic-cinegraph",
                    "asset_version_id": "synthetic-frame-v1",
                    "checksum": source["checksum"],
                    "source_frame": 12,
                    "fps_num": 24,
                    "fps_den": 1,
                },
            }
        ],
    }
    if mode == "mask":
        mask = await upload("white")
        semantics["spatial"] = {
            "kind": "mask",
            "reference_input_asset_id": source["asset_id"],
            "mask_input_asset_id": mask["asset_id"],
            "mask_checksum": mask["checksum"],
            "coordinate_space": "source_pixels",
        }
    else:
        # 合成queueへの受付のみ。課金providerの実行は行わない。
        semantics["accept_metered_generation"] = True
        for control in ("width", "height", "seed"):
            semantics.pop(control)
    payload = {
        "preset": {
            "preset_id": b.preset.preset_id,
            "revision_policy": "pinned",
            "preset_revision_id": b.preset.revision_id,
        },
        "provenance": {"origin_system": "cinegraph"},
        "idempotency_key": "cinegraph:foreign-owner:" + mode,
        "image_semantics": semantics,
    }
    preflight = await b.client.post(
        "/api/v1/external/image-generations/preflight", json=payload, headers=headers
    )
    assert preflight.status_code == 200, preflight.text
    assert not b.queue._runs and not write_scopes
    submitted = await b.client.post(
        "/api/v1/external/image-generations", json=payload, headers=headers
    )
    assert submitted.status_code == 202, submitted.text
    replay = await b.client.post(
        "/api/v1/external/image-generations", json=payload, headers=headers
    )
    assert replay.status_code == 202 and replay.json()["run_id"] == submitted.json()["run_id"]
    assert len(b.queue._runs) == len(write_scopes) == 1
    assert [current.role for current in read_scopes] == [MembershipRole.WORKER] * 2
    assert write_scopes[0].role == MembershipRole.EDITOR
    for current in [*read_scopes, *write_scopes]:
        assert (current.principal_id, current.workspace_id, current.project_id) == (
            PRINCIPAL,
            WORKSPACE,
            PROJECT,
        )
    authenticated = await b.lifecycle.resolve("Bearer " + value["access_token"])
    assert authenticated.scope.role == MembershipRole.WORKER and not authenticated.scope.can_write()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["ungranted", "wrong_revision", "cross_project"])
async def test_foreign_preset_read_scope_never_bypasses_grant_or_project(boundary, target):
    b = boundary
    other_scope = (
        b.scope.model_copy(update={"project_id": "prj_other_synthetic"})
        if target == "cross_project"
        else b.scope
    )
    other = b.presets.create(
        other_scope,
        {
            "name": "非許可合成Preset",
            "prompt": {"positive": "synthetic"},
            "model_family": "image",
            "model_id": b.preset.model_id,
        },
    )
    if target == "cross_project":
        # 誤った登録pinがあっても、Preset storeのproject境界は維持する。
        async with b.factory() as db:
            (await db.get(CompanionConnection, CONNECTION)).preset_pins = {
                other.preset_id: other.revision_id
            }
            await db.commit()
    preset_id = b.preset.preset_id if target == "wrong_revision" else other.preset_id
    payload = {
        "preset": {
            "preset_id": preset_id,
            "revision_policy": "pinned",
            "preset_revision_id": other.revision_id,
        },
        "provenance": {"origin_system": "cinegraph"},
        "idempotency_key": "cinegraph:denied:" + target,
    }
    headers = bearer(await issued(b))
    for path in [
        "/api/v1/external/image-generations/preflight",
        "/api/v1/external/image-generations",
    ]:
        response = await b.client.post(path, json=payload, headers=headers)
        assert response.status_code == (409 if target == "cross_project" else 404), response.text
    assert not b.queue._runs


@pytest.mark.asyncio
async def test_wrong_connection_refresh_does_not_consume_token(boundary):
    b = boundary
    value = await issued(b)
    wrong = await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"], connection_id="cnx_other_synthetic"))
    assert wrong.status_code == 401
    assert (await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"]))).status_code == 200


@pytest.mark.asyncio
async def test_canonical_signout_revokes_bound_family_without_new_rotation(boundary):
    b = boundary
    value = await issued(b)
    result = await b.client.post("/api/v1/auth/signout", json={"schema_version": "1.0", "refresh_token": value["refresh_token"]})
    assert result.status_code == 200 and result.json()["revoked"] is True
    assert (await b.client.get("/api/v1/auth/session", headers=bearer(value))).status_code == 401
    assert (await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"]))).status_code == 401


@pytest.mark.asyncio
async def test_unknown_peer_and_invalid_body_are_rate_limited_without_echo(boundary):
    b = boundary
    body = issue_body(client_id="other")
    for _ in range(60):
        assert (await b.client.post(ROOT, json=body)).status_code == 422
    response = await b.client.post(ROOT, json=body, headers={"X-Forwarded-For": "another-peer"})
    assert response.status_code == 429 and PROOF not in response.text


@pytest.mark.asyncio
async def test_failed_binding_write_rolls_back_canonical_issue(boundary, monkeypatch):
    b = boundary
    async def fail(*_args):
        raise RuntimeError("synthetic transaction failure")
    monkeypatch.setattr(b.service, "_cap_expiry", fail)
    with pytest.raises(RuntimeError, match="synthetic transaction"):
        await b.service.issue(CompanionIssueRequest(**issue_body()))
    async with b.factory() as db:
        assert not (await db.scalars(select(CompanionSessionBinding))).all()
        assert not (await db.scalars(select(RefreshTokenFamily).where(RefreshTokenFamily.principal_id == PRINCIPAL))).all()


@pytest.mark.asyncio
async def test_unconfigured_bridge_fails_closed():
    app = create_app()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://synthetic") as client:
        assert (await client.post(ROOT, json=issue_body())).status_code == 503


@pytest.mark.asyncio
async def test_reserved_principal_cannot_enter_bootstrap_session_route(boundary):
    b = boundary
    app = create_app(auth_lifecycle=b.lifecycle, auth_resolver=b.lifecycle,
                     companion_sessions=b.service, queue=b.queue,
                     bootstrap_authenticator=lambda _proof: PRINCIPAL)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://synthetic") as client:
        result = await client.post("/api/v1/auth/session", json={"schema_version": "1.0", "grant_type": "bootstrap_token",
                                   "bootstrap_token": "bst_synthetic_not_a_real_bootstrap_credential"})
        assert result.status_code == 401


@pytest.mark.asyncio
async def test_postgres_concurrent_refresh_is_single_use_and_replay_revokes(boundary):
    b = boundary
    if b.sqlite:
        pytest.skip("row lock競合は隔離PostgreSQLで検証する")
    value = await issued(b)
    request = CompanionRefreshRequest(**refresh_body(value["refresh_token"]))
    results = await asyncio.gather(b.service.refresh(request), b.service.refresh(request), return_exceptions=True)
    assert sum(isinstance(x, tuple) for x in results) == 1
    assert sum(isinstance(x, RefreshReuseDetected) for x in results) == 1
    async with b.factory() as db:
        assert (await db.get(RefreshTokenFamily, value["session"]["family_id"])).revoked_at is not None


async def cancellation_session(b):
    # 承認済みconnectionの合成fixtureだけをv2へ切り替える。実登録は行わない。
    async with b.factory() as db:
        row = await db.get(CompanionConnection, CONNECTION)
        row.contract_version = CONTRACT_VERSION_CANCEL
        row.credential_version += 1
        await db.commit()
    response = await b.client.post(ROOT, json=issue_body(contract_version=CONTRACT_VERSION_CANCEL))
    assert response.status_code == 201, response.text
    value = response.json()
    assert value["contract_version"] == CONTRACT_VERSION_CANCEL
    assert value["session"]["allowed_operations"] == list(OPERATIONS_BY_VERSION[CONTRACT_VERSION_CANCEL])
    return value


async def submit_external(b, value, key="cancel-synthetic"):
    payload = {"preset": {"preset_id": b.preset.preset_id, "revision_policy": "pinned",
                          "preset_revision_id": b.preset.revision_id},
               "provenance": {"origin_system": "cinegraph"}, "idempotency_key": key}
    response = await b.client.post("/api/v1/external/image-generations", json=payload, headers=bearer(value))
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


@pytest.mark.asyncio
async def test_v1_cancel_denied_without_changing_run_or_blocking_poll(boundary):
    b = boundary
    value = await issued(b)
    # v1からv2を要求しても権限は増えない。
    assert (await b.client.post(ROOT, json=issue_body(contract_version=CONTRACT_VERSION_CANCEL))).status_code == 401
    run_id = await submit_external(b, value)
    before = await b.queue.events(b.scope, run_id)
    denied = await b.client.post(f"/api/v1/external/image-generations/{run_id}/cancel", json={}, headers=bearer(value))
    assert denied.status_code == 403
    polled = await b.client.get(f"/api/v1/external/image-generations/{run_id}", headers=bearer(value))
    assert polled.status_code == 200 and polled.json()["status"] == "queued"
    assert (await b.queue.events(b.scope, run_id)) == before


@pytest.mark.asyncio
async def test_owner_cannot_use_companion_cancel_but_existing_jobs_cancel_still_works(boundary):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    owner_headers = {"Authorization": "Bearer " + b.owner.access_token}
    response = await b.client.post(f"/api/v1/external/image-generations/{run_id}/cancel", json={}, headers=owner_headers)
    assert response.status_code == 403 and not (await b.queue.get_run(b.scope, run_id)).cancel_requested
    response = await b.client.post(f"/api/v1/jobs/{run_id}/cancel", json={}, headers=owner_headers)
    assert response.status_code == 200 and response.json()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_version_approval_invalidates_old_binding_and_refresh_version_is_pinned(boundary):
    b = boundary
    old = await issued(b)
    value = await cancellation_session(b)
    assert (await b.client.get("/api/v1/auth/session", headers=bearer(old))).status_code == 401
    assert (await b.client.post(ROOT + "/refresh", json=refresh_body(old["refresh_token"]))).status_code == 401
    assert (await b.client.post(ROOT, json=issue_body())).status_code == 401
    assert (await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"]))).status_code == 401
    rotated = await b.client.post(ROOT + "/refresh", json=refresh_body(value["refresh_token"], contract_version=CONTRACT_VERSION_CANCEL))
    assert rotated.status_code == 200 and rotated.json()["contract_version"] == CONTRACT_VERSION_CANCEL
    assert rotated.json()["session"]["allowed_operations"] == list(OPERATIONS_BY_VERSION[CONTRACT_VERSION_CANCEL])


@pytest.mark.asyncio
@pytest.mark.parametrize("running", [False, True])
async def test_v2_cancel_is_idempotent_and_keeps_poll_collect_routes(boundary, running):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    if running:
        lease = await b.queue.claim_next(b.scope, "synthetic-worker")
        await b.queue.start(b.scope, lease)
    path = f"/api/v1/external/image-generations/{run_id}"
    first = await b.client.post(path + "/cancel", json={}, headers=bearer(value))
    assert first.status_code == 200, first.text
    assert first.json()["run_id"] == run_id and first.json()["cancel_requested"] is True
    assert first.json()["status"] == ("running" if running else "cancelled")
    before = await b.queue.events(b.scope, run_id)
    repeats = await asyncio.gather(*(b.client.post(path + "/cancel", json={}, headers=bearer(value)) for _ in range(4)))
    assert all(r.status_code == 200 and r.json() == first.json() for r in repeats)
    assert (await b.queue.events(b.scope, run_id)) == before
    assert (await b.client.get(path, headers=bearer(value))).status_code == 200
    assert (await b.client.get("/api/v1/external/presets", headers=bearer(value))).status_code == 200
    # v2でも広いJobs取消・再試行・queue操作を追加しない。
    for other in (f"/api/v1/jobs/{run_id}/cancel", f"/api/v1/jobs/{run_id}/retry"):
        assert (await b.client.post(other, json={}, headers=bearer(value))).status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["principal", "workspace", "project", "ordinary", "video", "provenance"])
async def test_cancel_never_mutates_another_connection_scope_or_non_external_run(boundary, other):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    data = (await b.queue.get_run(b.scope, run_id)).request_json.copy()
    scope = b.scope.model_copy(update={"principal_id": PRINCIPAL})
    if other == "principal": scope = b.scope
    elif other == "workspace": scope = scope.model_copy(update={"workspace_id": opaque_id("wsp")})
    elif other == "project": scope = scope.model_copy(update={"project_id": opaque_id("prj")})
    elif other == "ordinary": data.pop("external_submission")
    elif other == "video":
        data["purpose"] = "video_prompt"
        data["output_kind"] = "video"
        data.update(video_plan_id=opaque_id("vpl"), video_application_id=opaque_id("vapp"), video_job_id=opaque_id("vjob"))
    elif other == "provenance": data.pop("external_provenance")
    other_run = (await b.queue.create_run(scope, data, idempotency_key="other-cancel-synthetic")).run
    before = await b.queue.events(scope, other_run.run_id)
    result = await b.client.post(f"/api/v1/external/image-generations/{other_run.run_id}/cancel", json={}, headers=bearer(value))
    assert result.status_code == 404, result.text
    assert (await b.queue.get_run(scope, other_run.run_id)).status == RunStatus.QUEUED
    assert (await b.queue.events(scope, other_run.run_id)) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"workspace_id": WORKSPACE}, {"run_id": "run_other_synthetic"}, {"force": True}])
async def test_cancel_request_rejects_scope_target_and_force_fields(boundary, body):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    response = await b.client.post(f"/api/v1/external/image-generations/{run_id}/cancel", json=body, headers=bearer(value))
    assert response.status_code == 422
    assert not (await b.queue.get_run(b.scope, run_id)).cancel_requested


@pytest.mark.asyncio
@pytest.mark.parametrize("completed_first", [False, True])
async def test_cancel_completion_race_preserves_canonical_success_and_output(boundary, completed_first):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    lease = await b.queue.claim_next(b.scope, "synthetic-worker")
    await b.queue.start(b.scope, lease)
    await b.queue.mark_output_pending(b.scope, lease)
    output_id = opaque_id("outv")
    path = f"/api/v1/external/image-generations/{run_id}/cancel"
    if completed_first:
        await b.queue.complete(b.scope, lease, output_id)
        before = await b.queue.events(b.scope, run_id)
        response = await b.client.post(path, json={}, headers=bearer(value))
        assert response.json()["status"] == "succeeded" and not response.json()["cancel_requested"]
        assert (await b.queue.events(b.scope, run_id)) == before
    else:
        response, _done = await asyncio.gather(b.client.post(path, json={}, headers=bearer(value)),
                                             b.queue.complete(b.scope, lease, output_id))
        assert response.status_code == 200
    final = await b.queue.get_run(b.scope, run_id)
    assert final.status == RunStatus.SUCCEEDED and final.output_version_id == output_id


@pytest.mark.asyncio
async def test_cancel_before_worker_claim_cannot_be_completed_or_claimed(boundary):
    b = boundary
    value = await cancellation_session(b)
    run_id = await submit_external(b, value)
    lease = await b.queue.claim_next(b.scope, "synthetic-worker")
    await b.client.post(f"/api/v1/external/image-generations/{run_id}/cancel", json={}, headers=bearer(value))
    with pytest.raises(InvalidTransition):
        await b.queue.start(b.scope, lease)
    assert (await b.queue.get_run(b.scope, run_id)).status == RunStatus.CANCELLED
    assert await b.queue.claim_next(b.scope, "synthetic-worker") is None


@pytest.mark.asyncio
async def test_postgres_cancel_row_lock_idempotence_completion_race_and_output_retention(boundary):
    """実PGの既存RunStoreで取消とfenced completeを競合させる。出力は合成DB fixture。"""
    b = boundary
    if b.sqlite:
        pytest.skip("隔離PostgreSQLのRun row lock検証")
    parsed = make_url(os.environ["COMPANION_SYNTHETIC_DATABASE_URL"])
    assert parsed.host == "127.0.0.1" and parsed.port == 56739 and parsed.database == "companion_synthetic"
    engine = create_async_engine(parsed.set(database="companion_runs_synthetic"))
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    value = await cancellation_session(b)
    template_id = await submit_external(b, value)
    template = (await b.queue.get_run(b.scope, template_id)).request_json
    scope = b.scope.model_copy(update={"principal_id": PRINCIPAL})
    store = PostgresRunStore(factory)
    try:
        # 取消・fencing・出力保持に必要な実schemaだけを使う。
        # 未使用workflow等へのnullable FKはfixtureから除き、Run/Asset/Outputのscope FKは維持する。
        tables = MetaData()
        selected = {"principals", "workspaces", "projects", "assets", "execution_manifests", "runs",
                    "idempotency_keys", "run_leases", "run_attempts", "run_events", "outbox_events", "outputs", "output_versions"}
        for name in selected:
            table = Base.metadata.tables[name].to_metadata(tables)
            for constraint in list(table.constraints):
                if isinstance(constraint, ForeignKeyConstraint) and any(fk.target_fullname.split(".")[0] not in selected for fk in constraint.elements):
                    table.constraints.remove(constraint)
                    for fk in constraint.elements:
                        table.foreign_keys.discard(fk)
                        fk.parent.foreign_keys.discard(fk)
        async with engine.begin() as db:
            await db.run_sync(tables.create_all)
        async with factory() as db:
            if await db.get(Workspace, WORKSPACE) is None:
                db.add(Workspace(id=WORKSPACE, name="合成取消"))
                db.add(Principal(id=PRINCIPAL, display_name="合成取消", principal_type="service"))
                await db.flush()
                db.add(Project(id=PROJECT, workspace_id=WORKSPACE, name="合成取消"))
                await db.commit()
        b.app.state.studio.run_store = store

        async def events(run_id):
            async with factory() as db:
                return [(r.id, r.event_type, r.status, r.payload_json) for r in
                        (await db.scalars(select(RunEvent).where(RunEvent.run_id == run_id).order_by(RunEvent.sequence))).all()]

        for mode in ("queued", "running", "completed_first", "cancel_first", "concurrent"):
            run = await store.create_run(scope, template, idempotency_key="cancel-pg:" + opaque_id("run"))
            path = f"/api/v1/external/image-generations/{run.run_id}"
            if mode == "queued":
                first = await b.client.post(path + "/cancel", json={}, headers=bearer(value))
                assert first.status_code == 200 and first.json()["status"] == "cancelled"
                before = await events(run.run_id)
                repeats = await asyncio.gather(*(b.client.post(path + "/cancel", json={}, headers=bearer(value)) for _ in range(4)))
                assert all(r.json() == first.json() for r in repeats)
                assert await events(run.run_id) == before
                continue
            claim = await store.claim_next(scope, "synthetic-pg-worker")
            lease = SimpleNamespace(run_id=claim[0], worker_id=claim[1], fencing_token=claim[2])
            assert lease.run_id == run.run_id
            await store.transition(scope, run.run_id, RunStatus.RUNNING, worker_id=lease.worker_id, fencing_token=lease.fencing_token)
            if mode == "running":
                first = await b.client.post(path + "/cancel", json={}, headers=bearer(value))
                assert first.status_code == 200 and first.json()["status"] == "running" and first.json()["cancel_requested"]
                before = await events(run.run_id)
                repeats = await asyncio.gather(*(b.client.post(path + "/cancel", json={}, headers=bearer(value)) for _ in range(4)))
                assert all(r.json() == first.json() for r in repeats) and await events(run.run_id) == before
                await store.cancel_with_lease(scope, run.run_id, lease.worker_id, lease.fencing_token)
                assert (await store.get_run(scope, run.run_id)).status == RunStatus.CANCELLED
                continue
            await store.mark_output_pending(scope, run.run_id, lease.worker_id, lease.fencing_token)
            asset_id, manifest_id, output_id, version_id = (opaque_id(prefix) for prefix in ("ast", "man", "out", "outv"))
            checksum = hashlib.sha256(run.run_id.encode()).hexdigest()
            # FK・immutabilityを保持する合成出力行。GPU生成した成果物とは主張しない。
            async with factory() as db:
                db.add(Asset(id=asset_id, workspace_id=WORKSPACE, project_id=PROJECT, checksum=checksum,
                             mime_type="image/png", byte_size=0, storage_key="synthetic-cancel:" + asset_id))
                db.add(ExecutionManifest(id=manifest_id, workspace_id=WORKSPACE, project_id=PROJECT,
                                         run_id=run.run_id, executor_kind="local_image_tool", manifest_json={"synthetic": True}))
                await db.flush()
                db.add(Output(id=output_id, workspace_id=WORKSPACE, project_id=PROJECT, asset_id=asset_id,
                              run_id=run.run_id, manifest_id=manifest_id, checksum=checksum))
                await db.flush()
                db.add(OutputVersion(id=version_id, workspace_id=WORKSPACE, project_id=PROJECT, output_id=output_id,
                                     asset_id=asset_id, run_id=run.run_id, manifest_id=manifest_id, version=1, checksum=checksum))
                await db.commit()
            complete = partial(store.complete, scope, run.run_id, lease.worker_id, lease.fencing_token, version_id)
            if mode == "completed_first":
                await complete()
                before = await events(run.run_id)
                response = await b.client.post(path + "/cancel", json={}, headers=bearer(value))
                assert response.status_code == 200 and response.json()["status"] == "succeeded"
                assert not response.json()["cancel_requested"] and await events(run.run_id) == before
            elif mode == "cancel_first":
                response = await b.client.post(path + "/cancel", json={}, headers=bearer(value))
                assert response.status_code == 200 and response.json()["cancel_requested"]
                await complete()
            else:
                response, _done = await asyncio.gather(b.client.post(path + "/cancel", json={}, headers=bearer(value)), complete())
                assert response.status_code == 200
            final = await store.get_run(scope, run.run_id)
            assert final.status == RunStatus.SUCCEEDED and final.output_version_id == version_id
            before = await events(run.run_id)
            assert (await b.client.post(path + "/cancel", json={}, headers=bearer(value))).json()["status"] == "succeeded"
            assert await events(run.run_id) == before
            assert (await b.client.get(path, headers=bearer(value))).status_code == 200
            async with factory() as db:
                assert (await db.get(OutputVersion, version_id)).checksum == checksum
                assert await db.get(Asset, asset_id) is not None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_pinned_cinegraph_client_against_loopback_server(boundary, tmp_path):
    """任意の77 dependencyを通常testへ導入せず、明示した固定Git snapshotだけを読む。"""
    checkout = os.environ.get("CINEGRAPH_SCOPED_CLIENT_CHECKOUT")
    b = boundary
    if not checkout or b.sqlite:
        pytest.skip("明示した77固定checkoutと隔離PostgreSQLでのみ実行する")
    pin = os.environ.get("CINEGRAPH_SCOPED_CLIENT_SHA", "d37d0f696a5965db2f024fdd9c385135f8a939f5")
    assert len(pin) == 40 and all(c in "0123456789abcdef" for c in pin)
    checkout = str(Path(checkout).resolve())
    # 77の同時作業中の差分を実行しない。固定Git objectから必要な5 moduleだけ読む。
    snapshot = tmp_path / "cinegraph-fixed-client"
    for relative in ("cinegraph/__init__.py", "cinegraph/companion_http.py", "cinegraph/providers/contracts.py",
                     "cinegraph/providers/image_operation.py", "cinegraph/providers/workbench_auth.py"):
        data = await asyncio.to_thread(subprocess.check_output, ["git", "-C", checkout, "show", pin + ":" + relative])
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    modules_before = set(sys.modules)
    sys.path.insert(0, str(snapshot))
    import uvicorn
    from cinegraph.companion_http import CompanionHTTP
    from cinegraph.providers.workbench_auth import (
        ConnectionSessionIssuer,
        ScopedSessionClient,
        SessionCompanionHTTP,
        WorkbenchConnectionConfig,
    )
    from sqlalchemy.pool import NullPool

    # server threadとpytest loopの間でasyncpg connectionを共有しない。
    engine = create_async_engine(os.environ["COMPANION_SYNTHETIC_DATABASE_URL"], poolclass=NullPool)
    lifecycle = PostgresAuthLifecycle(async_sessionmaker(engine, expire_on_commit=False, autoflush=False), b.tokens)
    app = create_app(auth_lifecycle=lifecycle, auth_resolver=lifecycle, queue=b.queue,
                     preset_store=b.presets, storage=b.app.state.studio.storage,
                     adapter=FakeComfyAdapter(checkpoint_names=("test-model.safetensors",)))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, log_level="error", lifespan="off"))
    thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
    thread.start()
    try:
        for _ in range(500):
            if server.started:
                break
            await asyncio.sleep(0.01)
        assert server.started
        config = WorkbenchConnectionConfig(url, CONNECTION, WORKSPACE, PROJECT)

        def client():
            issuer = ConnectionSessionIssuer(CompanionHTTP(url), config, proof=lambda: PROOF)
            auth = ScopedSessionClient(issuer, config.expected_scope())
            return auth, SessionCompanionHTTP(url, auth)

        auth, http = client()
        access = await asyncio.to_thread(auth.access_token)
        next_access = await asyncio.to_thread(auth.after_unauthorized, access)
        assert next_access != access
        catalog = await asyncio.to_thread(http.json, "/api/v1/external/presets", headers={})
        assert catalog["items"][0]["preset_id"] == b.preset.preset_id
        payload = {"preset": {"preset_id": b.preset.preset_id, "revision_policy": "pinned", "preset_revision_id": b.preset.revision_id},
                   "provenance": {"origin_system": "cinegraph"}, "idempotency_key": "cinegraph:synthetic:fixedclient01"}
        submitted = await asyncio.to_thread(http.json, "/api/v1/external/image-generations", headers={}, payload=payload)
        _restarted_auth, restarted_http = client()
        collected = await asyncio.to_thread(restarted_http.json, "/api/v1/external/image-generations/" + submitted["run_id"], headers={})
        assert collected["run_id"] == submitted["run_id"] and len(b.queue._runs) == 1
    finally:
        server.should_exit = True
        await asyncio.to_thread(thread.join, 10)
        sock.close()
        await engine.dispose()
        sys.path.remove(str(snapshot))
        for name in set(sys.modules) - modules_before:
            if name == "cinegraph" or name.startswith("cinegraph."):
                del sys.modules[name]
        assert not thread.is_alive()
