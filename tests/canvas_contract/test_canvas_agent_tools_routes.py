"""Focused HTTP contract tests for optional Canvas Agent image-context tools."""

from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.canvas_agent_tools import select_image_context_families
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.moss_caption import MOSS_CAPTION_RUNTIME_PROFILE_ID
from PIL import Image

from apps.api.canvas_agent_tools_routes import create_canvas_agent_tools_router

_image = io.BytesIO()
Image.new("RGB", (2, 2), (32, 64, 96)).save(_image, format="PNG")
PNG_BYTES = _image.getvalue()
CHECKSUM = hashlib.sha256(PNG_BYTES).hexdigest()


def scope(
    role: MembershipRole = MembershipRole.EDITOR, *, project_id: str | None = "prj_fixture_0001"
) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_fixture_0001",
        session_id="ses_fixture_0001",
        workspace_id="wsp_fixture_0001",
        project_id=project_id,
        role=role,
    )


def request_body(**overrides: Any) -> dict[str, Any]:
    body = {
        "source_type": "asset",
        "source_id": "ast_fixture_0001",
        "checksum": CHECKSUM,
        "user_instruction": "このキャラを再現して",
        "user_opt_in": True,
        "tagger_license_acknowledged": False,
        "idempotency_key": "image-context-req-0001",
    }
    body.update(overrides)
    return body


class FakeMossService:
    def __init__(
        self, *, enabled: bool = True, profiles: list[dict[str, str]] | None = None
    ) -> None:
        self.enabled = enabled
        self.profiles = profiles or [
            {
                "profile_id": MOSS_CAPTION_RUNTIME_PROFILE_ID,
                "label": "Existing MOSS",
                "model_revision": "rev",
            }
        ]
        self.capability_calls: list[ScopeContext] = []
        self.create_calls: list[tuple[ScopeContext, Any]] = []

    def capabilities(self, current_scope: ScopeContext) -> Any:
        self.capability_calls.append(current_scope)
        return SimpleNamespace(
            enabled=self.enabled,
            profiles=self.profiles if self.enabled else [],
            reason=None if self.enabled else "no_verified_image_caption_profile",
        )

    async def create_job(self, current_scope: ScopeContext, payload: Any) -> Any:
        self.create_calls.append((current_scope, payload))
        source = payload.sources[0]
        return SimpleNamespace(
            job_id="mcap_job_fixture_0001",
            status="queued",
            items=(
                SimpleNamespace(
                    source_type=source.source_type,
                    source_id=source.source_id,
                    checksum=source.checksum,
                ),
            ),
        )


class FakeTaggerService:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.calls: list[bytes] = []

    def capabilities(self) -> dict[str, Any]:
        return {"available": self.available, "unavailableReason": None if self.available else "model_bundle_missing"}

    async def analyze_image_bytes_async(self, image_bytes: bytes, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(image_bytes)
        assert kwargs["threshold"] == 0.55
        return {
            "threshold": 0.55,
            "tags": [{"tag": "long_hair", "confidence": 0.91, "group": "general"}],
            "groups": {"general": [{"tag": "long_hair", "confidence": 0.91}]},
            "model": {"taggerId": "cl-tagger-v2-v2_01a", "variant": "v2_01a", "provider": "cpu"},
        }


class FakeRunStore:
    async def resolve_asset_metadata(self, current_scope: ScopeContext, asset_id: str) -> Any:
        return SimpleNamespace(
            asset_id=asset_id,
            workspace_id=current_scope.workspace_id,
            project_id=current_scope.project_id,
            checksum=CHECKSUM,
            mime_type="image/png",
            state="ready",
            storage_key="fixture/cas",
            byte_size=len(PNG_BYTES),
            label="fixture.png",
            metadata={},
        )

    async def resolve_output_version_source(self, current_scope: ScopeContext, output_version_id: str) -> dict[str, str]:
        assert current_scope.project_id is not None
        return {
            "output_version_id": output_version_id,
            "asset_id": "ast_fixture_0001",
            "checksum": CHECKSUM,
        }


class FakeStorage:
    def verify(self, _key: str, checksum: str) -> bool:
        return checksum == CHECKSUM

    def open(self, _key: str):
        return io.BytesIO(PNG_BYTES)


def client_for(
    current_scope: ScopeContext,
    service: Any = None,
    *,
    tagger_service: Any = None,
    app_entrypoint: str = "direct",
    run_store: Any = None,
    storage: Any = None,
) -> TestClient:
    state = SimpleNamespace(
        moss_caption_service=service,
        reference_tagger_service=tagger_service,
        app_entrypoint=app_entrypoint,
        run_store=run_store or FakeRunStore(),
        storage=storage or FakeStorage(),
    )
    app = FastAPI()
    app.include_router(
        create_canvas_agent_tools_router(lambda: state, lambda: current_scope)
    )
    return TestClient(app)


def test_family_selection_preserves_exact_cross_family_request() -> None:
    assert select_image_context_families(
        "このキャラを再現して、髪型だけ引き継いで、衣装とポーズはそのまま。背景は新しく変えて"
    ) == ("character", "attire", "hair", "pose")
    assert select_image_context_families(
        "Recreate this character, keep only the outfit, preserve the hair and face, and use a new background."
    ) == ("character", "attire", "hair", "face")
    assert select_image_context_families("このキャラを再現して、髪型だけ変えて") == ("character",)
    assert select_image_context_families("Keep only the hair and change the outfit.") == ("hair",)
    assert select_image_context_families("Keep the character and change only the outfit.") == (
        "character",
    )
    assert select_image_context_families("Keep the character, change only the outfit.") == (
        "character",
    )
    assert select_image_context_families(
        "Do not change the character, change only the outfit."
    ) == ("character",)
    assert select_image_context_families("Keep the character the same except for the outfit.") == (
        "character",
    )
    assert select_image_context_families("Keep the hair but not the outfit.") == ("hair",)
    assert select_image_context_families("このキャラクターは変えずに衣装だけ変えて") == (
        "character",
    )


def test_ordinary_instruction_does_not_force_any_tool_even_after_opt_in() -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(user_instruction="A quiet watercolor portrait near a river"),
        )

    assert response.status_code == 200
    assert response.json() == {
        "requested_families": [],
        "vision": {"status": "not_requested"},
        "tagger": {"status": "not_requested"},
    }
    assert service.capability_calls == []
    assert service.create_calls == []
    assert tagger.calls == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"user_opt_in": False},
        {"user_opt_in": None},
    ],
)
def test_missing_or_false_opt_in_is_rejected_without_tool_calls(overrides: dict[str, Any]) -> None:
    service = FakeMossService()
    with client_for(scope(), service) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context", json=request_body(**overrides)
        )

    assert response.status_code == 422
    assert service.capability_calls == []
    assert service.create_calls == []


def test_absent_opt_in_is_rejected() -> None:
    service = FakeMossService()
    body = request_body()
    del body["user_opt_in"]
    with client_for(scope(), service) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=body)
    assert response.status_code == 422
    assert service.capability_calls == []


def test_write_project_scope_is_required_before_any_tool_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()

    def unexpected_parse(_instruction: str) -> tuple[str, ...]:
        raise AssertionError("instruction parsing must follow the project write guard")

    monkeypatch.setattr(
        "apps.api.canvas_agent_tools_routes.select_image_context_families", unexpected_parse
    )
    with client_for(scope(MembershipRole.VIEWER), service, tagger_service=tagger) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=request_body())

    assert response.status_code == 403
    assert service.capability_calls == []
    assert service.create_calls == []
    assert tagger.calls == []


@pytest.mark.parametrize(
    ("source_type", "source_id"),
    [
        ("asset", "ast_fixture_0001"),
        ("output_version", "outv_fixture_0001"),
    ],
)
def test_opted_in_family_queues_existing_moss_with_exact_pinned_source(
    source_type: str, source_id: str
) -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                source_type=source_type,
                source_id=source_id,
                user_instruction="この衣装だけ引き継いで、髪型も維持して",
            ),
        )

    assert response.status_code == 200
    assert response.json() == {
        "requested_families": ["attire", "hair"],
        "vision": {"status": "queued", "job_id": "mcap_job_fixture_0001"},
        "tagger": {"status": "unauthorized", "reason": "model_license_acknowledgement_required"},
    }
    assert len(service.capability_calls) == 1
    assert len(service.create_calls) == 1
    _current_scope, payload = service.create_calls[0]
    assert payload.profile_id == MOSS_CAPTION_RUNTIME_PROFILE_ID
    assert len(payload.sources) == 1
    assert payload.sources[0].model_dump() == {
        "source_type": source_type,
        "source_id": source_id,
        "checksum": CHECKSUM,
    }
    assert payload.idempotency_key.startswith("canvas-agent-image-context-")
    assert tagger.calls == []


def test_unavailable_moss_profile_never_creates_a_job_but_tagger_bridge_is_independent() -> None:
    service = FakeMossService(enabled=False)
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=request_body())

    assert response.status_code == 200
    assert response.json() == {
        "requested_families": ["character"],
        "vision": {"status": "unavailable", "reason": "no_verified_image_caption_profile"},
        "tagger": {"status": "unauthorized", "reason": "model_license_acknowledgement_required"},
    }
    assert service.capability_calls
    assert service.create_calls == []
    assert tagger.calls == []


def test_enabled_capability_without_existing_dark_scarlett_profile_is_unavailable() -> None:
    service = FakeMossService(
        enabled=True,
        profiles=[{"profile_id": "some-other-profile", "label": "Other", "model_revision": "x"}],
    )
    with client_for(scope(), service, tagger_service=FakeTaggerService()) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=request_body())
    assert response.status_code == 200
    assert response.json()["vision"] == {
        "status": "unavailable",
        "reason": "no_verified_image_caption_profile",
    }
    assert service.create_calls == []


@pytest.mark.parametrize("source_type", ["asset", "output_version"])
def test_tagger_service_bridge_returns_confidence_with_scoped_source_and_license_ack(source_type: str) -> None:
    service = FakeTaggerService()
    source_id = "ast_fixture_0001" if source_type == "asset" else "outv_fixture_0001"
    with client_for(scope(), tagger_service=service) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                source_type=source_type,
                source_id=source_id,
                user_instruction="この画像のキャラクターを分析",
                tagger_license_acknowledged=True,
            ),
        )
    assert response.status_code == 200, response.text
    result = response.json()["tagger"]
    assert result["status"] == "ok"
    assert result["threshold"] == 0.55
    assert result["tags"] == [{"tag": "long_hair", "confidence": 0.91, "group": "general"}]
    assert service.calls == [PNG_BYTES]


def test_public_entry_never_runs_tagger_even_with_acknowledgement() -> None:
    service = FakeTaggerService()
    with client_for(scope(), tagger_service=service, app_entrypoint="public") as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(tagger_license_acknowledged=True),
        )
    assert response.status_code == 200, response.text
    assert response.json()["tagger"] == {"status": "unauthorized", "reason": "personal_local_entry_required"}
    assert service.calls == []


def test_normal_api_mounts_canvas_agent_image_context_route() -> None:
    from apps.api.main import create_app

    with TestClient(create_app(scope=scope())) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(user_instruction="a quiet watercolor portrait"),
        )

    assert response.status_code == 200
    assert response.json() == {
        "requested_families": [],
        "vision": {"status": "not_requested"},
        "tagger": {"status": "not_requested"},
    }


def test_explicit_tagger_engine_never_calls_moss_and_returns_7_families() -> None:
    from generation_studio.canvas_agent_tools import CANVAS_IMAGE_CONTEXT_FAMILIES

    service = FakeMossService()
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                user_instruction="この画像のタグを推定して",
                tagger_license_acknowledged=True,
                image_context_engine="tagger",
            ),
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["requested_families"] == list(CANVAS_IMAGE_CONTEXT_FAMILIES)
    assert data["tagger"]["status"] == "ok"
    assert data["tagger"]["tags"] == [{"tag": "long_hair", "confidence": 0.91, "group": "general"}]
    assert data["vision"] == {"status": "not_requested"}
    assert tagger.calls == [PNG_BYTES]
    assert service.capability_calls == []
    assert service.create_calls == []


def test_explicit_vision_engine_never_calls_tagger_and_queues_moss() -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                user_instruction="この画像を分析",
                tagger_license_acknowledged=True,
                image_context_engine="vision",
            ),
        )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["vision"] == {"status": "queued", "job_id": "mcap_job_fixture_0001"}
    assert data["tagger"] == {"status": "not_requested"}
    assert len(service.capability_calls) == 1
    assert len(service.create_calls) == 1
    assert tagger.calls == []


@pytest.mark.parametrize("explicit_engine", [None, "auto"])
def test_auto_engine_backward_compatible_when_omitted_or_explicit(explicit_engine: str | None) -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()
    body = request_body(
        user_instruction="この衣装だけ引き継いで、髪型も維持して",
        tagger_license_acknowledged=True,
    )
    if explicit_engine is not None:
        body["image_context_engine"] = explicit_engine
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["requested_families"] == ["attire", "hair"]
    assert data["vision"] == {"status": "queued", "job_id": "mcap_job_fixture_0001"}
    assert data["tagger"]["status"] == "ok"
    assert len(service.create_calls) == 1
    assert len(tagger.calls) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"image_context_engine": "invalid_engine"},
        {"image_context_engine": "llm"},
        {"unexpected_field": "disallowed"},
    ],
)
def test_invalid_engine_enum_and_extra_fields_rejected(overrides: dict[str, Any]) -> None:
    service = FakeMossService()
    tagger = FakeTaggerService()
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(**overrides),
        )
    assert response.status_code == 422
    assert service.capability_calls == []
    assert service.create_calls == []
    assert tagger.calls == []


def test_explicit_tagger_unavailable_does_not_fallback_to_vision() -> None:
    service = FakeMossService(enabled=True)
    tagger = FakeTaggerService(available=False)
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                tagger_license_acknowledged=True,
                image_context_engine="tagger",
            ),
        )
    assert response.status_code == 200
    data = response.json()
    assert data["tagger"] == {"status": "unavailable", "reason": "model_bundle_missing"}
    assert data["vision"] == {"status": "not_requested"}
    assert service.capability_calls == []
    assert service.create_calls == []


def test_explicit_vision_unavailable_does_not_fallback_to_tagger() -> None:
    service = FakeMossService(enabled=False)
    tagger = FakeTaggerService(available=True)
    with client_for(scope(), service, tagger_service=tagger) as client:
        response = client.post(
            "/api/v1/canvas/agent/tools/image-context",
            json=request_body(
                tagger_license_acknowledged=True,
                image_context_engine="vision",
            ),
        )
    assert response.status_code == 200
    data = response.json()
    assert data["vision"] == {"status": "unavailable", "reason": "no_verified_image_caption_profile"}
    assert data["tagger"] == {"status": "not_requested"}
    assert tagger.calls == []


def test_idempotency_propagation_distinct_per_engine() -> None:
    from apps.api.canvas_agent_tools_routes import _scoped_tool_idempotency_key

    current_scope = scope()
    key_auto = _scoped_tool_idempotency_key(current_scope, "req-idempotent-001", "auto")
    key_tagger = _scoped_tool_idempotency_key(current_scope, "req-idempotent-001", "tagger")
    key_vision = _scoped_tool_idempotency_key(current_scope, "req-idempotent-001", "vision")
    assert key_auto != key_tagger
    assert key_auto != key_vision
    assert key_tagger != key_vision
    assert key_auto.startswith("canvas-agent-image-context-")
    assert key_tagger.startswith("canvas-agent-image-context-")
    assert key_vision.startswith("canvas-agent-image-context-")


def test_face_parser_uses_kao_and_keeps_all_7_families() -> None:
    from generation_studio.canvas_agent_tools import CANVAS_IMAGE_CONTEXT_FAMILIES

    assert select_image_context_families("このキャラの顔の特徴を維持して") == ("character", "face")
    assert select_image_context_families("顔だけ引き継いで") == ("face",)
    assert select_image_context_families("この画像を分析") == CANVAS_IMAGE_CONTEXT_FAMILIES
    assert len(CANVAS_IMAGE_CONTEXT_FAMILIES) == 7


def test_auto_image_context_preserves_legacy_idempotency_namespace() -> None:
    import hashlib
    import json
    from apps.api.canvas_agent_tools_routes import _scoped_tool_idempotency_key
    current = scope()
    public_key = "req-idempotent-001"
    legacy = json.dumps([current.workspace_id, current.project_id,
                        current.principal_id, public_key],
                       ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    expected = "canvas-agent-image-context-" + hashlib.sha256(legacy).hexdigest()
    assert _scoped_tool_idempotency_key(current, public_key) == expected
    assert _scoped_tool_idempotency_key(current, public_key, "auto") == expected
    assert _scoped_tool_idempotency_key(current, public_key, "vision") != expected


def test_wd_selection_uses_wd_default_without_cl_ack(monkeypatch) -> None:
    import apps.api.canvas_agent_tools_routes as routes

    class FakeWd(FakeTaggerService):
        def __init__(self, _root):
            super().__init__()
        def capabilities(self):
            return {"available": True, "defaultThreshold": 0.35}
        async def analyze_image_bytes_async(self, image_bytes, **kwargs):
            self.calls.append(image_bytes)
            assert kwargs["threshold"] == 0.35
            return {"threshold": 0.35, "tags": [{"tag": "synthetic", "confidence": 0.8, "group": "general"}], "model": {"taggerId": "wd-eva02-tagger-2026-canary", "variant": "canary", "provider": "cpu"}}
    monkeypatch.setattr(routes, "WdCanaryService", FakeWd)
    with client_for(scope(), tagger_service=FakeTaggerService()) as client:
        response = client.post("/api/v1/canvas/agent/tools/image-context", json=request_body(user_instruction="この画像のキャラクターを分析", image_context_engine="tagger", tagger_model_id="wd-eva02-tagger-2026-canary", tagger_license_acknowledged=False))
    assert response.status_code == 200
    result = response.json()["tagger"]
    assert result["threshold"] == 0.35
    assert result["model"]["tagger_id"] == "wd-eva02-tagger-2026-canary"
    assert result["tags"][0]["tag"] == "synthetic"
