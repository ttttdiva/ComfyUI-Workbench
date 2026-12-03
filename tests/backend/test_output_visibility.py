from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, OutputVersion, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue

from apps.api.output_visibility_routes import create_output_visibility_router


def _scope(role: MembershipRole = MembershipRole.EDITOR, workspace: str | None = None, project: str | None = None) -> ScopeContext:
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=workspace or opaque_id("wsp"), project_id=project or opaque_id("prj"), role=role)


def _version(scope: ScopeContext, output_id: str, version: int = 1) -> OutputVersion:
    return OutputVersion(output_id=output_id, workspace_id=scope.workspace_id, project_id=str(scope.project_id), asset_id=opaque_id("ast"), run_id=opaque_id("run"), manifest_id=opaque_id("man"), version=version, checksum="a" * 64)


class _State:
    def __init__(self, queue: InMemoryRunQueue) -> None:
        self.run_store = queue


def test_hide_and_restore_outputs_without_touching_versions() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    output_id = opaque_id("out")
    first, second = _version(scope, output_id, 1), _version(scope, output_id, 2)
    other = _version(scope, opaque_id("out"))
    for item in (first, second, other):
        queue._output_versions[item.output_version_id] = item
    app = FastAPI()
    app.include_router(create_output_visibility_router(lambda: _State(queue), lambda: scope))
    client = TestClient(app)

    hidden = client.post("/api/v1/output-versions/visibility", json={"output_version_ids": [first.output_version_id], "hidden": True})
    assert hidden.status_code == 200, hidden.text
    # Hiding works per Output: every version of that output is hidden.
    assert hidden.json()["output_version_ids"] == sorted([first.output_version_id, second.output_version_id])
    assert client.get("/api/v1/output-versions/hidden").json()["output_version_ids"] == sorted([first.output_version_id, second.output_version_id])
    # Nothing is deleted.
    assert set(queue._output_versions) == {first.output_version_id, second.output_version_id, other.output_version_id}

    restored = client.post("/api/v1/output-versions/visibility", json={"output_version_ids": [second.output_version_id], "hidden": False})
    assert restored.status_code == 200
    assert client.get("/api/v1/output-versions/hidden").json()["output_version_ids"] == []


def test_visibility_is_scoped_and_requires_write() -> None:
    owner = _scope()
    queue = InMemoryRunQueue()
    item = _version(owner, opaque_id("out"))
    queue._output_versions[item.output_version_id] = item
    other_app = FastAPI()
    other_app.include_router(create_output_visibility_router(lambda: _State(queue), lambda: _scope()))
    assert TestClient(other_app).post("/api/v1/output-versions/visibility", json={"output_version_ids": [item.output_version_id], "hidden": True}).status_code == 404
    viewer_app = FastAPI()
    viewer = _scope(MembershipRole.VIEWER, owner.workspace_id, owner.project_id)
    viewer_app.include_router(create_output_visibility_router(lambda: _State(queue), lambda: viewer))
    viewer_client = TestClient(viewer_app)
    assert viewer_client.post("/api/v1/output-versions/visibility", json={"output_version_ids": [item.output_version_id], "hidden": True}).status_code == 403
    assert viewer_client.get("/api/v1/output-versions/hidden").status_code == 200
    assert viewer_client.post("/api/v1/output-versions/visibility", json={"output_version_ids": ["../etc/passwd"], "hidden": True}).status_code == 422
