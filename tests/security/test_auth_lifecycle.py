from __future__ import annotations

import json
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from generation_studio.auth_lifecycle import (
    AuthLifecycleError,
    InMemoryAuthLifecycle,
    InvalidRefreshToken,
    RefreshReuseDetected,
    ScopeDenied,
    ScopeMembership,
    TokenExpired,
)
from generation_studio.domain import MembershipRole, opaque_id
from generation_studio.security import AuthenticationError, TokenService


class FakeClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 8, 8, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.value

    def advance(self, **kwargs: int) -> None:
        self.value += timedelta(**kwargs)


def _ids() -> tuple[str, str, str, str]:
    return opaque_id("prn"), opaque_id("wsp"), opaque_id("prj"), opaque_id("ses")


def _service() -> TokenService:
    return TokenService(pepper="unit-test-pepper", access_ttl=timedelta(minutes=5), refresh_ttl=timedelta(days=7))


def test_issue_returns_opaque_once_and_export_is_hash_only() -> None:
    principal, workspace, project, session_id = _ids()
    clock = FakeClock()
    auth = InMemoryAuthLifecycle(_service(), clock=clock)

    issued = auth.issue(principal, workspace, project, role=MembershipRole.EDITOR, session_id=session_id)

    assert issued.access_token.startswith("sta_")
    assert issued.refresh_token.startswith("str_")
    assert issued.access_token_hash != issued.access_token
    assert issued.refresh_token_hash != issued.refresh_token
    assert len(issued.access_token_hash) == 64
    assert len(issued.refresh_token_hash) == 64
    assert "<redacted>" in repr(issued)
    assert issued.access_token not in repr(issued)
    assert issued.refresh_token not in repr(issued)

    exported = auth.export_state()
    encoded = json.dumps(exported, sort_keys=True)
    assert issued.access_token not in encoded
    assert issued.refresh_token not in encoded
    assert all("token" not in event.to_dict().get("metadata", {}) for event in auth.audit_events())
    assert exported["schema_version"] == 1
    assert exported["token_hash"] == "hmac-sha256"


def test_access_resolution_rechecks_membership_role_policy_and_expiry() -> None:
    principal, workspace, project, _ = _ids()
    clock = FakeClock()
    current_role = {"value": MembershipRole.EDITOR}

    def membership(prn: str, wsp: str, prj: str | None) -> ScopeMembership:
        return ScopeMembership(prn, wsp, prj, current_role["value"], policy_version=3)

    auth = InMemoryAuthLifecycle(
        _service(),
        clock=clock,
        membership_resolver=membership,
        role_policy={"image.write": {MembershipRole.OWNER, MembershipRole.EDITOR}},
    )
    issued = auth.issue(principal, workspace, project, role=MembershipRole.EDITOR)

    context = auth.authenticate_access(issued.access_token, operation="image.write")
    assert context.scope.role is MembershipRole.EDITOR
    assert context.scope.policy_version == 3
    assert context.family_id == issued.family_id

    current_role["value"] = MembershipRole.VIEWER
    with pytest.raises(ScopeDenied):
        auth.authenticate_access(issued.access_token, operation="image.write")

    clock.advance(minutes=6)
    with pytest.raises(TokenExpired):
        auth.authenticate_access(issued.access_token)


def test_refresh_is_single_use_and_reuse_revokes_the_complete_family() -> None:
    principal, workspace, project, _ = _ids()
    clock = FakeClock()
    auth = InMemoryAuthLifecycle(_service(), clock=clock)
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)

    rotated = auth.refresh(issued.refresh_token)
    assert rotated.session_id == issued.session_id
    assert rotated.family_id == issued.family_id
    assert rotated.generation == 1
    assert rotated.refresh_token != issued.refresh_token
    with pytest.raises(AuthenticationError):
        auth.authenticate_access(issued.access_token)

    with pytest.raises(RefreshReuseDetected):
        auth.refresh(issued.refresh_token)
    with pytest.raises(InvalidRefreshToken):
        auth.refresh(rotated.refresh_token)
    with pytest.raises(AuthenticationError):
        auth.authenticate_access(rotated.access_token)

    event_types = [event.event_type for event in auth.audit_events()]
    assert "refresh_rotated" in event_types
    assert "refresh_reuse_detected" in event_types
    assert "family_revoked" in event_types


def test_explicit_session_and_family_revoke_are_idempotent() -> None:
    principal, workspace, project, _ = _ids()
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    first = auth.issue(principal, workspace, project)
    second = auth.issue(principal, workspace, project)

    assert auth.revoke_session(first.session_id, reason="user sign-out") is True
    assert auth.revoke_session(first.session_id, reason="user sign-out") is False
    with pytest.raises(AuthenticationError):
        auth.authenticate_access(first.access_token)
    assert auth.authenticate_access(second.access_token).session_id == second.session_id

    assert auth.revoke_family(second.family_id, reason="account disabled") is True
    assert auth.revoke_family(second.family_id, reason="account disabled") is False
    with pytest.raises(AuthenticationError):
        auth.authenticate_access(second.access_token)
    assert [event.event_type for event in auth.audit_events()].count("family_revoked") == 1


def test_cross_scope_refresh_is_rejected_without_consuming_the_token() -> None:
    principal, workspace, project, _ = _ids()
    other_workspace = opaque_id("wsp")
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    issued = auth.issue(principal, workspace, project, role=MembershipRole.EDITOR)

    with pytest.raises(ScopeDenied):
        auth.authenticate_access(issued.access_token, workspace_id=other_workspace)
    with pytest.raises(ScopeDenied):
        auth.refresh(issued.refresh_token, workspace_id=other_workspace)

    # A rejected cross-scope attempt must not burn the single-use refresh.
    assert auth.refresh(issued.refresh_token).generation == 1


def test_missing_or_changed_membership_fails_closed() -> None:
    principal, workspace, project, _ = _ids()
    state: dict[str, ScopeMembership | None] = {"membership": ScopeMembership(principal, workspace, project, MembershipRole.OWNER)}
    auth = InMemoryAuthLifecycle(
        _service(),
        clock=FakeClock(),
        membership_resolver=lambda *_args: state["membership"],
    )
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)
    assert auth.authenticate_access(issued.access_token).scope.role is MembershipRole.OWNER
    state["membership"] = None
    with pytest.raises(ScopeDenied):
        auth.authenticate_access(issued.access_token)
    with pytest.raises(ScopeDenied):
        auth.refresh(issued.refresh_token)


def test_export_restore_keeps_hashes_and_rotation_state_across_restart() -> None:
    principal, workspace, project, _ = _ids()
    clock = FakeClock()
    service = _service()
    auth = InMemoryAuthLifecycle(service, clock=clock)
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)
    exported = auth.export_state()
    restored = InMemoryAuthLifecycle.restore(exported, token_service=service, clock=clock)

    assert restored.authenticate_access(issued.access_token).session_id == issued.session_id
    rotated = restored.refresh(issued.refresh_token)
    assert rotated.generation == 1
    assert issued.access_token not in json.dumps(restored.export_state())
    assert issued.refresh_token not in json.dumps(restored.export_state())

    # A consumed refresh remains represented by its digest after restart, so a
    # replay still revokes the family instead of becoming an unknown token.
    restored_snapshot = restored.export_state()
    restarted_again = InMemoryAuthLifecycle.restore(restored_snapshot, token_service=service, clock=clock)
    with pytest.raises(RefreshReuseDetected):
        restarted_again.refresh(issued.refresh_token)


def test_concurrent_refresh_has_one_winner_and_replay_revokes_family() -> None:
    principal, workspace, project, _ = _ids()
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)

    def attempt() -> str:
        try:
            return auth.refresh(issued.refresh_token).refresh_token
        except RefreshReuseDetected:
            return "reused"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: attempt(), range(2)))
    assert sum(result != "reused" for result in results) == 1
    assert results.count("reused") == 1
    with pytest.raises(AuthenticationError):
        # The winner's new access is invalidated by family reuse detection.
        auth.authenticate_access(next(result for result in results if result != "reused"))


def test_sign_out_uses_consumed_refresh_history_to_revoke_without_rotation() -> None:
    principal, workspace, project, _ = _ids()
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)
    rotated = auth.refresh(issued.refresh_token)

    # The browser may hold the pre-rotation credential when its refresh fetch
    # was aborted.  The retained history row still identifies the family.
    assert auth.revoke_family_by_refresh_token(issued.refresh_token, reason="user_sign_out") is True
    assert auth.revoke_family_by_refresh_token(issued.refresh_token, reason="user_sign_out") is False
    with pytest.raises(InvalidRefreshToken):
        auth.refresh(rotated.refresh_token)


def test_secret_like_reasons_are_redacted_and_tampered_snapshot_rejected() -> None:
    principal, workspace, project, _ = _ids()
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    issued = auth.issue(principal, workspace, project)
    auth.revoke_session(issued.session_id, reason="Authorization bearer token leaked")
    exported = auth.export_state()
    assert "Authorization bearer token leaked" not in json.dumps(exported)
    assert "redacted" in json.dumps(exported)

    malformed = dict(exported)
    malformed["schema_version"] = 999
    with pytest.raises(AuthLifecycleError):
        InMemoryAuthLifecycle.restore(malformed, token_service=_service(), clock=FakeClock())


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("principal_id", "prn_foo/barbaz"),
        ("workspace_id", "wsp_foo..bar"),
        ("project_id", "prj_foo/barbaz"),
        ("session_id", "ses_foo/../bar"),
        ("family_id", "rtf_foo.barbaz"),
    ],
)
def test_issue_rejects_noncanonical_scope_and_lifecycle_ids(field: str, value: str) -> None:
    principal, workspace, project, session_id = _ids()
    kwargs: dict[str, str] = {"principal_id": principal, "workspace_id": workspace, "project_id": project, "session_id": session_id}
    kwargs[field] = value
    if field == "family_id":
        kwargs.pop("family_id", None)
    with pytest.raises(ScopeDenied):
        InMemoryAuthLifecycle(_service(), clock=FakeClock()).issue(**kwargs, family_id=value if field == "family_id" else None)


def test_revoke_boundaries_reject_noncanonical_ids() -> None:
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    with pytest.raises(ScopeDenied):
        auth.revoke_session("ses_../escape")
    with pytest.raises(ScopeDenied):
        auth.revoke_family("rtf_name/escape")


def test_policy_version_is_monotonic_for_issue_and_membership_rechecks() -> None:
    principal, workspace, project, _ = _ids()
    state = {"version": 2}

    def membership(prn: str, wsp: str, prj: str | None) -> ScopeMembership:
        return ScopeMembership(prn, wsp, prj, MembershipRole.EDITOR, policy_version=state["version"])

    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock(), membership_resolver=membership)
    with pytest.raises(ScopeDenied):
        auth.issue(principal, workspace, project, policy_version=3)

    state["version"] = 3
    issued = auth.issue(principal, workspace, project, policy_version=2)
    state["version"] = 2
    with pytest.raises(ScopeDenied):
        auth.authenticate_access(issued.access_token)
    with pytest.raises(ScopeDenied):
        auth.refresh(issued.refresh_token)


@pytest.mark.parametrize("mutation", [
    "bad_access_hash",
    "family_principal_mismatch",
    "session_generation_mismatch",
    "invalid_project",
    "invalid_role",
    "bad_current_refresh",
    "used_current_refresh",
    "refresh_session_cross_link",
    "non_boolean_used",
])
def test_restore_rejects_tampered_hash_scope_and_rotation_state(mutation: str) -> None:
    principal, workspace, project, _ = _ids()
    service = _service()
    auth = InMemoryAuthLifecycle(service, clock=FakeClock())
    issued = auth.issue(principal, workspace, project, role=MembershipRole.OWNER)
    snapshot = deepcopy(auth.export_state())
    family = snapshot["families"][0]
    session = snapshot["sessions"][0]
    refresh = snapshot["refresh_tokens"][0]

    if mutation == "bad_access_hash":
        session["access_token_hash"] = "../not-a-digest"
    elif mutation == "family_principal_mismatch":
        family["principal_id"] = opaque_id("prn")
    elif mutation == "session_generation_mismatch":
        session["generation"] = 1
    elif mutation == "invalid_project":
        session["project_id"] = "prj_foo/barbaz"
    elif mutation == "invalid_role":
        session["role"] = "owner/../admin"
    elif mutation == "bad_current_refresh":
        session["current_refresh_hash"] = "a" * 64
    elif mutation == "used_current_refresh":
        refresh["used"] = True
    elif mutation == "refresh_session_cross_link":
        refresh["session_id"] = opaque_id("ses")
    elif mutation == "non_boolean_used":
        refresh["used"] = 1
    else:  # pragma: no cover - parameterized list is exhaustive
        raise AssertionError(mutation)

    with pytest.raises(AuthLifecycleError):
        InMemoryAuthLifecycle.restore(snapshot, token_service=service, clock=FakeClock())
    # A rejected restore does not mutate an already-live lifecycle.
    assert auth.authenticate_access(issued.access_token).session_id == issued.session_id


@pytest.mark.parametrize(
    "metadata",
    [
        {"nested": {"refresh_token": "redacted"}},
        {"nested": {"value": "sta_AAAAAAAAAAAAAAAA"}},
        {"nested": {"path": "C:\\private\\tokens"}},
        {"nested": {"value": "../../private/tokens"}},
    ],
)
def test_audit_metadata_is_recursively_secret_and_path_safe(metadata: dict[str, object]) -> None:
    principal, workspace, project, _ = _ids()
    auth = InMemoryAuthLifecycle(_service(), clock=FakeClock())
    issued = auth.issue(principal, workspace, project)
    session = auth._sessions[issued.session_id]  # type: ignore[attr-defined]
    with pytest.raises(AuthLifecycleError):
        auth._record("test_event", session, metadata=metadata)  # type: ignore[attr-defined]

    snapshot = auth.export_state()
    snapshot["audit"] = [dict(snapshot["audit"][0], metadata=metadata)]
    with pytest.raises(AuthLifecycleError):
        InMemoryAuthLifecycle.restore(snapshot, token_service=_service(), clock=FakeClock())
