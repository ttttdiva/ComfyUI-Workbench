from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic_core import PydanticCustomError

import apps.api.main as api
from generation_studio.canvas import InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id

SECRET = "synthetic_secret_do_not_emit_84917"


def scope():
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
                        workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entries: dict[str, int]
    items: list[int]


class FailingStore(InMemoryCanvasStore):
    def __init__(self, validation):
        super().__init__()
        self.validation = validation

    async def list_canvases(self, *args, **kwargs):
        if self.validation:
            Model.model_validate({"items": [SECRET], "entries": {f"{SECRET}{i}": SECRET for i in range(20)}, SECRET: SECRET})
        raise ValueError(SECRET)


@pytest.mark.parametrize("validation", [False, True])
def test_canvas_list_failure_metadata_is_value_free(tmp_path, monkeypatch, caplog, validation):
    path = tmp_path / "failure.jsonl"
    monkeypatch.setattr(api, "_CANVAS_DIAGNOSTIC_PATH", path)
    with caplog.at_level(logging.DEBUG), TestClient(api.create_app(scope=scope(), canvas_store=FailingStore(validation))) as client:
        response = client.get("/api/v1/canvases")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    raw = path.read_text(encoding="utf-8")
    record = json.loads(raw)
    assert record["phase"] == "list"
    assert record["exception"] == ("ValidationError" if validation else "ValueError")
    assert record["frames"][-1]["module"] == "apps/api/main.py"
    assert record["frames"][-1]["line"] > 0
    assert record["frames"][-1]["function"] == "_canvas_call"
    if validation:
        assert record["error_count"] == 22
        assert len(record["errors"]) == 8
        assert all(e == {"loc": ["<redacted>", "<redacted>"], "type": "int_parsing"} for e in record["errors"])
    assert SECRET not in response.text + raw + caplog.text + repr(record)
    assert all(SECRET not in repr(r.exc_info) for r in caplog.records)


def test_diagnostic_write_failure_preserves_422(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_CANVAS_DIAGNOSTIC_PATH", tmp_path)  # directory cannot be opened as a file
    with TestClient(api.create_app(scope=scope(), canvas_store=FailingStore(False))) as client:
        response = client.get("/api/v1/canvases")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert SECRET not in response.text


def test_validation_numeric_index_and_unknown_type_are_bounded(tmp_path, monkeypatch):
    path = tmp_path / "failure.jsonl"
    monkeypatch.setattr(api, "_CANVAS_DIAGNOSTIC_PATH", path)
    try:
        Model.model_validate({"entries": {}, "items": [SECRET]})
    except ValueError as exc:
        api._record_canvas_failure("detail", exc)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["errors"] == [{"loc": ["<redacted>", 0], "type": "int_parsing"}]
    assert SECRET not in repr(record)

    class CustomModel(BaseModel):
        item: str

        @field_validator("item")
        @classmethod
        def reject(cls, value):
            raise PydanticCustomError(SECRET, SECRET)

    try:
        CustomModel(item=SECRET)
    except ValueError as exc:
        api._record_canvas_failure("detail", exc)
    raw = path.read_text(encoding="utf-8")
    assert json.loads(raw)["errors"] == [{"loc": ["<redacted>"], "type": "other"}]
    assert SECRET not in raw


@pytest.mark.parametrize(("method", "url", "phase"), [("post", "/api/v1/canvases", "create"), ("get", "/api/v1/canvases/canvas_test", "detail")])
def test_other_canvas_boundaries(tmp_path, monkeypatch, method, url, phase):
    class Store(InMemoryCanvasStore):
        async def create_canvas(self, *args, **kwargs):
            raise ValueError(SECRET)

        async def get_hydration(self, *args, **kwargs):
            raise ValueError(SECRET)

    path = tmp_path / "failure.jsonl"
    monkeypatch.setattr(api, "_CANVAS_DIAGNOSTIC_PATH", path)
    with TestClient(api.create_app(scope=scope(), canvas_store=Store())) as client:
        response = getattr(client, method)(url, **({"json": {"title": "synthetic"}} if method == "post" else {}))
    assert response.status_code == 422
    assert json.loads(path.read_text(encoding="utf-8"))["phase"] == phase
    assert SECRET not in response.text + path.read_text(encoding="utf-8")
