from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from generation_studio.sequence import InMemorySequenceStore, SequenceService

from apps.api.drawing_plan_routes import create_drawing_plan_router
from apps.api.sequence_routes import create_sequence_router
from tests.backend.test_drawing_plan import _document, _plan


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {},
        }


def _client(*, viewer: bool = False) -> tuple[TestClient, SequenceService]:
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {
            "run_id": "run_drawing_plan",
            "status": "succeeded",
            "output_version_ids": ["outv_drawing01"],
        },
    )
    app = FastAPI()

    def guard(_service):
        if viewer:
            raise HTTPException(status_code=403, detail="viewer")

    app.include_router(create_sequence_router(service, write_guard=guard))
    app.include_router(create_drawing_plan_router(service, write_guard=guard))
    return TestClient(app), service


def _create(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/sequences",
        json={
            "id": "seq_drawing_plan",
            "title": "Routes",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_drawing_plan",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        },
    )
    assert response.status_code == 201
    return response.json()


def _plan_body(document, **overrides):
    return _plan(document, **overrides)


def test_get_drawing_plan_404_when_missing():
    client, _service = _client()
    source = _create(client)
    response = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan")
    assert response.status_code == 404
    assert client.get("/api/v1/sequences/seq_missing/drawing-plan").status_code == 404


def test_put_save_and_get_roundtrip():
    client, _service = _client()
    source = _create(client)
    document = _document()
    saved = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    )
    assert saved.status_code == 200
    body = saved.json()
    assert body["plan_revision"] == 1
    assert body["unchanged"] is False
    assert body["plan"]["title"] == "出発の作画"
    assert body["plan"]["sha256"] == body["plan_sha256"]
    assert body["source_snapshot_sha256"] == "snapshot-sha"
    assert body["sequence_revision"] == source["revision"] + 1
    fetched = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan")
    assert fetched.status_code == 200
    assert fetched.json()["plan"]["title"] == "出発の作画"
    assert fetched.json()["plan_revision"] == 1
    assert fetched.json()["versions"] == []


def test_put_same_content_returns_same_result_without_new_version():
    client, _service = _client()
    source = _create(client)
    document = _document()
    first = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    ).json()
    second = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": first["sequence_revision"], "plan": _plan_body(document)},
    )
    assert second.status_code == 200
    assert second.json()["unchanged"] is True
    assert second.json()["plan_revision"] == 1
    assert second.json()["sequence_revision"] == first["sequence_revision"]
    assert second.json()["versions"] == []
    sequence = client.get(f"/api/v1/sequences/{source['id']}").json()
    assert sequence["revision"] == first["sequence_revision"]


def test_put_edit_creates_new_version_and_keeps_old():
    client, _service = _client()
    source = _create(client)
    document = _document()
    first = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    ).json()
    second = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={
            "sequence_revision": first["sequence_revision"],
            "plan": _plan_body(document, title="出発の作画・改訂"),
        },
    )
    assert second.status_code == 200
    assert second.json()["plan_revision"] == 2
    assert [item["revision"] for item in second.json()["versions"]] == [1]
    assert second.json()["versions"][0]["sha256"] == first["plan_sha256"]


def test_put_stale_revision_409():
    client, _service = _client()
    source = _create(client)
    document = _document()
    response = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    )
    assert response.status_code == 200
    stale = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    )
    assert stale.status_code == 409
    assert stale.json()["detail"]["code"] == "sequence_revision_conflict"


def test_put_invalid_plan_422():
    client, _service = _client()
    source = _create(client)
    plan = _plan_body(_document(), mode="anime")
    response = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": plan},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "drawing_plan_invalid"
    assert any(error["code"] == "invalid_enum" for error in detail["errors"])
    sequence = client.get(f"/api/v1/sequences/{source['id']}").json()
    assert sequence["revision"] == source["revision"]


def test_post_validate_is_read_only():
    client, _service = _client()
    source = _create(client)
    plan = _plan_body(_document())
    plan["pages"][0]["panels"][0]["dialogues"][0]["text"] = "行こう"
    response = client.post(
        f"/api/v1/sequences/{source['id']}/drawing-plan/validate",
        json={"plan": plan},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["valid"] is False
    assert any(error["code"] == "dialogue_text_mismatch" for error in body["errors"])
    sequence = client.get(f"/api/v1/sequences/{source['id']}").json()
    assert sequence["revision"] == source["revision"]
    assert client.get(f"/api/v1/sequences/{source['id']}/drawing-plan").status_code == 404


def test_put_preserves_runs_and_adopted_output():
    client, _service = _client()
    source = _create(client)
    generated = client.post(
        f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/generate",
        json={"revision": source["revision"], "operation_idempotency_key": "generate-dp-01"},
    )
    assert generated.status_code == 202
    adopted = client.post(
        f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/adopt-output",
        json={"revision": generated.json()["revision"], "output_version_id": "outv_drawing01"},
    )
    assert adopted.status_code == 200
    current = client.get(f"/api/v1/sequences/{source['id']}").json()
    # 別 provenance は計画の保存で消えない。
    patched = client.patch(
        f"/api/v1/sequences/{source['id']}",
        json={"provenance": {"external_keep": {"x": 1}}, "revision": current["revision"]},
    )
    assert patched.status_code == 200
    current = patched.json()
    saved = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": current["revision"], "plan": _plan_body(_document())},
    )
    assert saved.status_code == 200
    sequence = client.get(f"/api/v1/sequences/{source['id']}").json()
    assert sequence["provenance"]["external_keep"] == {"x": 1}
    assert sequence["provenance"]["drawing_plan"]["current"]["revision"] == 1
    item = sequence["items"][0]
    assert item["item_id"] == "sqi_drawing_plan"
    assert len(item["runs"]) == 1
    assert item["runs"][0]["outputs"][0]["output_version_id"] == "outv_drawing01"
    history = client.get(
        f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/history"
    )
    assert history.status_code == 200
    assert history.json()["adopted_output_version_id"] == "outv_drawing01"


def test_viewer_write_guard_denies_put_but_allows_get():
    owner_client, service = _client()
    source = _create(owner_client)
    document = _document()
    saved = owner_client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": _plan_body(document)},
    )
    assert saved.status_code == 200
    viewer_app = FastAPI()

    def deny(_service):
        raise HTTPException(status_code=403, detail="viewer")

    viewer_app.include_router(create_sequence_router(service, write_guard=deny))
    viewer_app.include_router(create_drawing_plan_router(service, write_guard=deny))
    viewer = TestClient(viewer_app)
    assert viewer.get(f"/api/v1/sequences/{source['id']}/drawing-plan").status_code == 200
    assert viewer.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={
            "sequence_revision": saved.json()["sequence_revision"],
            "plan": _plan_body(document, title="別名"),
        },
    ).status_code == 403
    assert viewer.post(
        f"/api/v1/sequences/{source['id']}/drawing-plan/validate",
        json={"plan": _plan_body(document)},
    ).status_code == 200


def test_put_and_validate_type_errors_are_structured():
    client, _service = _client()
    source = _create(client)
    document = _document()

    def pages_int(plan):
        plan["pages"] = 42

    def speaker_list(plan):
        plan["utterances"][0]["speaker_character_id"] = []

    def utterance_ids_object(plan):
        plan["adaptation_decisions"][0]["utterance_ids"] = [{}]

    for label, mutate in [
        ("pages=42", pages_int),
        ("speaker=[]", speaker_list),
        ("utterance_ids=[{}]", utterance_ids_object),
    ]:
        plan = _plan_body(document)
        mutate(plan)
        response = client.put(
            f"/api/v1/sequences/{source['id']}/drawing-plan",
            json={"sequence_revision": source["revision"], "plan": plan},
        )
        assert response.status_code == 422, label
        detail = response.json()["detail"]
        assert detail["code"] == "drawing_plan_invalid", label
        assert any(error["code"] == "invalid_type" for error in detail["errors"]), label
        validated = client.post(
            f"/api/v1/sequences/{source['id']}/drawing-plan/validate",
            json={"plan": plan},
        )
        assert validated.status_code == 200, label
        assert validated.json()["valid"] is False, label
        assert any(
            error["code"] == "invalid_type" for error in validated.json()["errors"]
        ), label
    sequence = client.get(f"/api/v1/sequences/{source['id']}").json()
    assert sequence["revision"] == source["revision"]


def test_put_dialogue_kind_not_a_kind_422():
    client, _service = _client()
    source = _create(client)
    plan = _plan_body(_document())
    plan["pages"][0]["panels"][0]["dialogues"][0]["kind"] = "not-a-kind"
    response = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": plan},
    )
    assert response.status_code == 422
    assert any(
        error["code"] == "invalid_enum" for error in response.json()["detail"]["errors"]
    )
    validated = client.post(
        f"/api/v1/sequences/{source['id']}/drawing-plan/validate",
        json={"plan": plan},
    )
    assert validated.json()["valid"] is False


def test_put_speaker_change_returns_confirmation_not_error():
    client, _service = _client()
    source = _create(client)
    plan = _plan_body(_document())
    plan["characters"].append(
        {"id": "ch2", "name": "案内人", "appearance": "案内人", "material_refs": []}
    )
    plan["pages"][0]["panels"][0]["dialogues"][0]["speaker_character_id"] = "ch2"
    response = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan",
        json={"sequence_revision": source["revision"], "plan": plan},
    )
    assert response.status_code == 200
    body = response.json()
    confirmations = {item["code"]: item["message"] for item in body["needs_confirmation"]}
    assert "dialogue_speaker_mismatch" in confirmations
    assert "ch2" in confirmations["dialogue_speaker_mismatch"]
    fetched = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan")
    assert fetched.status_code == 200
    assert fetched.json()["plan"]["pages"][0]["panels"][0]["dialogues"][0][
        "speaker_character_id"
    ] == "ch2"


class _RecordingSessionFactory:
    """SQLを一切実行させない session_factory スタブ。呼ばれた回数だけ数える。"""

    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return _RecordingSession()


class _RecordingSession:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, statement):
        raise AssertionError("stub session must not execute SQL")


def _pg_scope(role):
    from generation_studio.domain import ScopeContext, opaque_id

    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


@pytest.mark.asyncio
async def test_scoped_postgres_update_refuses_viewer_write_before_db_access():
    """本番の書込拒否は guard モックではなく実際の PostgresSequenceService で確認する。

    viewer の update は _require_write で ScopeViolation になり、DB へは
    一切触れない。editor は guard を通過して DB 層まで到達する。
    """
    from generation_studio.domain import MembershipRole, ScopeViolation
    from generation_studio.sequence_postgres import PostgresSequenceService

    factory = _RecordingSessionFactory()
    postgres = PostgresSequenceService(factory)
    viewer = postgres.for_scope(_pg_scope(MembershipRole.VIEWER))
    with pytest.raises(ScopeViolation):
        await viewer.update("seq_dp1", {"provenance": {}, "revision": 1})
    assert factory.calls == 0

    editor = postgres.for_scope(_pg_scope(MembershipRole.EDITOR))
    with pytest.raises(AssertionError, match="stub session must not execute SQL"):
        await editor.update("seq_dp1", {"provenance": {}, "revision": 1})
    assert factory.calls >= 1


class _EmptyRowsResult:
    def all(self):
        return []


class _EmptyRowsSession:
    """行を返さない DB セッションのスタブ。空の本番DB相当。"""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, statement):
        return _EmptyRowsResult()


class _EmptyRowsSessionFactory:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return _EmptyRowsSession()


def test_main_app_wiring_refuses_viewer_drawing_plan_put():
    """実アプリ配線での viewer 書込拒否を確認する。

    create_app（main.py の実際の配線）＋実際の PostgresSequenceService を
    使い、viewer の PUT が ScopeViolation ハンドラ経由で 404 になり、
    計画が保存されないことを確認する。GET は読取として通る。
    """
    from fastapi.testclient import TestClient
    from generation_studio.domain import MembershipRole, ScopeViolation
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.sequence_postgres import PostgresSequenceService

    from apps.api.main import create_app

    viewer_scope = _pg_scope(MembershipRole.VIEWER)
    factory = _EmptyRowsSessionFactory()
    postgres = PostgresSequenceService(factory)
    postgres.selection_resolver = SelectionRegistry()
    # スコープ内投影キャッシュへ Sequence を1件だけ用意する。
    view = postgres.for_scope(viewer_scope)
    view._service.create(
        {
            "id": "seq_dp1",
            "title": "Routes",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_dp1",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }
    )
    app = create_app(
        scope=viewer_scope,
        queue=InMemoryRunQueue(),
        sequence_store=postgres,
    )
    # main.py は _IncludedRouter で遅延 include するため、app.routes の
    # 直下には APIRoute が並ばない。OpenAPI に展開される経路で確認する。
    openapi_paths = app.openapi()["paths"]
    assert "/api/v1/sequences/{sequence_id}/drawing-plan" in openapi_paths
    assert ScopeViolation in app.exception_handlers

    with TestClient(app) as client:
        sequence = client.get("/api/v1/sequences/seq_dp1").json()
        assert sequence["revision"] == 1
        response = client.put(
            "/api/v1/sequences/seq_dp1/drawing-plan",
            json={"sequence_revision": 1, "plan": _plan_body(_document())},
        )
        assert response.status_code == 404, response.text
        assert response.json()["error"]["code"] == "not_found"
        assert client.get("/api/v1/sequences/seq_dp1/drawing-plan").status_code == 404
        assert client.get("/api/v1/sequences/seq_dp1").json()["revision"] == 1


def test_source_snapshot_roundtrip_before_any_plan():
    client, _service = _client()
    source = _create(client)
    document = _document()
    response = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot")
    assert response.status_code == 404
    saved = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        json={
            "sequence_revision": source["revision"],
            "source_document": document,
        },
    )
    assert saved.status_code == 200
    body = saved.json()
    assert body["snapshot_revision"] == 1
    assert body["snapshot_sha256"] == "snapshot-sha"
    assert body["unchanged"] is False
    fetched = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot")
    assert fetched.status_code == 200
    assert fetched.json()["source_document"] == document
    by_sha = client.get(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        params={"snapshot_sha256": "snapshot-sha"},
    )
    assert by_sha.status_code == 200
    missing = client.get(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        params={"snapshot_sha256": "unknown-sha"},
    )
    assert missing.status_code == 404
    # 計画はまだ保存されていない。
    plan_response = client.get(f"/api/v1/sequences/{source['id']}/drawing-plan")
    assert plan_response.status_code == 404


def test_source_snapshot_same_sha_different_body_conflict():
    from generation_studio.manuscript_source import build_manuscript_source

    client, _service = _client()
    source = _create(client)
    document = _document()
    saved = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        json={
            "sequence_revision": source["revision"],
            "source_document": document,
        },
    )
    assert saved.status_code == 200
    rebound = build_manuscript_source(
        {
            "work": {"id": "w1", "title": "星の旅"},
            "episodes": [
                {
                    "id": "a",
                    "title": "出発",
                    "body": "差し替えられた本文。",
                    "body_etag": "etag-a2",
                    "current_rev_no": 4,
                }
            ],
            "characters": [],
        },
        "w1",
        "snapshot-sha",
    )
    conflict = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        json={
            "sequence_revision": saved.json()["sequence_revision"],
            "source_document": rebound,
        },
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "source_snapshot_sha_conflict"
    by_sha = client.get(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        params={"snapshot_sha256": "snapshot-sha"},
    )
    assert by_sha.status_code == 200
    assert by_sha.json()["source_document"] == document
    assert by_sha.json()["snapshot_revision"] == 1


def test_source_snapshot_conflict_and_viewer_write_denied():
    client, _service = _client()
    source = _create(client)
    document = _document()
    conflict = client.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        json={
            "sequence_revision": source["revision"] + 5,
            "source_document": document,
        },
    )
    assert conflict.status_code == 409
    viewer_app = FastAPI()

    def deny(_service):
        raise HTTPException(status_code=403, detail="viewer")

    viewer_app.include_router(create_sequence_router(_service, write_guard=deny))
    viewer_app.include_router(create_drawing_plan_router(_service, write_guard=deny))
    viewer = TestClient(viewer_app)
    denied = viewer.put(
        f"/api/v1/sequences/{source['id']}/drawing-plan/source-snapshot",
        json={
            "sequence_revision": source["revision"],
            "source_document": document,
        },
    )
    assert denied.status_code == 403
