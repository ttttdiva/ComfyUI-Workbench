"""local video provisionのbootstrap scope境界。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _module():
    path = ROOT / "scripts" / "video-provision-local.py"
    spec = importlib.util.spec_from_file_location("video_provision_local_auth_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _config() -> dict[str, str]:
    return {"workspace_id": "wsp_scope0001", "project_id": "prj_scope0001"}


def _session(**overrides: str) -> dict[str, str]:
    value = {
        "principal_id": "prn_scope0001",
        "session_id": "ses_scope0001",
        "workspace_id": "wsp_scope0001",
        "project_id": "prj_scope0001",
        "role": "owner",
    }
    value.update(overrides)
    return value


def test_bootstrap_scope_uses_server_session_and_target_scope() -> None:
    module = _module()

    scope = module._scope_from_bootstrap_session(_config(), _session())

    assert scope.principal_id == "prn_scope0001"
    assert scope.session_id == "ses_scope0001"
    assert scope.workspace_id == "wsp_scope0001"
    assert scope.project_id == "prj_scope0001"


@pytest.mark.parametrize("role", ["viewer", "editor"])
def test_readonly_bootstrap_scope_accepts_non_privileged_roles(role: str) -> None:
    module = _module()

    scope = module._scope_from_bootstrap_session(_config(), _session(role=role))

    assert scope.role.value == role


def test_write_scope_rejects_non_privileged_role_before_apply() -> None:
    module = _module()

    with pytest.raises(RuntimeError, match="owner or admin"):
        module._scope_from_bootstrap_session(_config(), _session(role="editor"), require_write=True)


@pytest.mark.parametrize(
    "session,match",
    [
        ({"workspace_id": "wsp_other0001"}, "does not match"),
        ({"role": "invalid"}, "role is invalid"),
        ({"session_id": ""}, "incomplete"),
    ],
)
def test_bootstrap_scope_rejects_invalid_or_foreign_session(session: dict[str, str], match: str) -> None:
    module = _module()

    with pytest.raises(RuntimeError, match=match):
        module._scope_from_bootstrap_session(_config(), _session(**session))


def test_token_only_wrapper_keeps_legacy_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _module()
    scope = object()
    monkeypatch.setattr(module, "_bootstrap_session", lambda _base, _path: ("access-token-in-memory", scope))

    assert module._bootstrap_session_token("http://127.0.0.1:8000", Path("config.json")) == "access-token-in-memory"
