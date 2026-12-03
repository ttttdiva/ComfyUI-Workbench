"""CineGraph専用の薄い発行bridge。既存認証のtransaction/rotationを再利用する。"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from .auth_postgres import AuthPostgresRepository, PostgresAuthLifecycle
from .domain import MembershipRole, ScopeViolation
from .models import (
    CompanionConnection,
    CompanionSessionBinding,
    Principal,
    RefreshTokenRecord,
    Session,
)
from .security import AuthContext, AuthenticationError

CONTRACT_VERSION = "cinegraph-workbench-session/1"
CONTRACT_VERSION_CANCEL = "cinegraph-workbench-session/2"
ALLOWED_OPERATIONS = (
    "assets.read", "assets.upload", "external.images.generate", "external.images.read", "presets.read",
)
OPERATIONS_BY_VERSION = {
    CONTRACT_VERSION: ALLOWED_OPERATIONS,
    CONTRACT_VERSION_CANCEL: (*ALLOWED_OPERATIONS, "external.images.cancel"),
}
CONTRACT_VERSION_VIDEO = "cinegraph-workbench-session/3"
OPERATIONS_BY_VERSION[CONTRACT_VERSION_VIDEO] = (*OPERATIONS_BY_VERSION[CONTRACT_VERSION_CANCEL], "external.videos.generate", "external.videos.read", "external.videos.cancel")
CONNECTION_PATTERN = r"^cnx_[A-Za-z0-9_-]{8,60}$"


class CompanionIssueRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    contract_version: Literal["cinegraph-workbench-session/1", "cinegraph-workbench-session/2", "cinegraph-workbench-session/3"]
    client_id: Literal["cinegraph"]
    connection_id: str = Field(pattern=CONNECTION_PATTERN)
    grant_type: Literal["connection_credential"]
    connection_proof: str = Field(min_length=32, max_length=512, repr=False, json_schema_extra={"writeOnly": True})


class CompanionRefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    contract_version: Literal["cinegraph-workbench-session/1", "cinegraph-workbench-session/2", "cinegraph-workbench-session/3"]
    client_id: Literal["cinegraph"]
    connection_id: str = Field(pattern=CONNECTION_PATTERN)
    refresh_token: str = Field(pattern=r"^str_[A-Za-z0-9_-]{8,256}$", repr=False, json_schema_extra={"writeOnly": True})


class CompanionRateLimited(Exception):
    """秘密値を含まないbridge専用rate limit。"""


class CompanionCancelRequest(BaseModel):
    """取消対象はURLと固定connectionから解決する。bodyによるscope指定は拒否する。"""

    model_config = ConfigDict(extra="forbid", strict=True)


class CompanionPeerLimiter:
    """未知接続/不正bodyの制限。trusted socket peerだけを使い、記録数も制限する。"""

    def __init__(self) -> None:
        self.windows: OrderedDict[str, tuple[float, int]] = OrderedDict()

    def consume(self, peer: str) -> None:
        now = time.monotonic()
        start, count = self.windows.get(peer, (now, 0))
        if now - start >= 60:
            start, count = now, 0
        self.windows[peer] = (start, count + 1)
        self.windows.move_to_end(peer)
        while len(self.windows) > 1024:
            self.windows.popitem(last=False)
        if count >= 60:
            raise CompanionRateLimited("companion rate limit exceeded")


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _reject() -> AuthenticationError:
    return AuthenticationError("companion credential is not permitted")


def _fingerprint(row: CompanionConnection) -> str:
    fields = [row.id, row.client_id, row.principal_id, row.workspace_id, row.project_id,
              row.proof_hash, row.credential_version, _utc(row.expires_at).isoformat(), row.preset_pins]
    # 0060で発行済みのv1 bindingは維持し、明示的なversion変更では失効する。
    if row.contract_version != CONTRACT_VERSION:
        fields.append(row.contract_version)
    if row.contract_version == CONTRACT_VERSION_VIDEO:
        fields.append(row.video_pins)
    return hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class CompanionGrant:
    connection_id: str
    principal_id: str
    workspace_id: str
    project_id: str
    preset_pins: dict[str, str]
    contract_version: str

    video_pins: dict[str, dict] = field(default_factory=dict)

    @property
    def allowed_operations(self) -> tuple[str, ...]:
        return OPERATIONS_BY_VERSION[self.contract_version]

    def claims(self) -> dict[str, Any]:
        return {"client_id": "cinegraph", "connection_id": self.connection_id,
                "allowed_operations": list(self.allowed_operations)}


def operation_for(method: str, path: str) -> str | None:
    """exact path/methodを許可。prefix一致で管理APIへ権限を広げない。"""
    if method == "POST" and path in {"/api/v1/external/video-generations", "/api/v1/external/video-generations/preflight"}:
        return "external.videos.generate"
    if method == "GET" and re.fullmatch(r"/api/v1/external/video-generations/vjob_[A-Za-z0-9_-]{8,160}", path):
        return "external.videos.read"
    if method == "POST" and re.fullmatch(r"/api/v1/external/video-generations/vjob_[A-Za-z0-9_-]{8,160}/cancel", path):
        return "external.videos.cancel"
    if method == "GET" and path == "/api/v1/auth/session":
        return "session.self"
    if method == "GET" and path == "/api/v1/external/presets":
        return "presets.read"
    if method == "POST" and path == "/api/v1/assets/upload":
        return "assets.upload"
    if method == "GET" and re.fullmatch(r"/api/v1/assets/ast_[A-Za-z0-9_-]{8,160}/content", path):
        return "assets.read"
    if method == "GET" and path == "/api/v1/reference-image-tagging/capabilities":
        return "assets.read"
    if method == "POST" and re.fullmatch(r"/api/v1/assets/ast_[A-Za-z0-9_-]{8,160}/tag-analysis", path):
        return "assets.read"
    if method == "GET" and re.fullmatch(r"/api/v1/external/image-generations/run_[A-Za-z0-9_-]{8,160}", path):
        return "external.images.read"
    if method == "POST" and re.fullmatch(r"/api/v1/external/image-generations/run_[A-Za-z0-9_-]{8,160}/cancel", path):
        return "external.images.cancel"
    if method == "POST" and path in {
        "/api/v1/external/image-generations", "/api/v1/external/image-generations/preflight",
    }:
        return "external.images.generate"
    return None


class CompanionSessionService:
    """登録API/独自token storeを作らず、承認済みDB接続だけを解決する。"""

    def __init__(self, lifecycle: PostgresAuthLifecycle, *, rate_limit: int = 20) -> None:
        self.lifecycle = lifecycle
        self.factory = lifecycle.session_factory
        self.tokens = lifecycle.token_service
        self.rate_limit = rate_limit

    def now(self) -> datetime:
        return _utc(self.lifecycle.clock() if self.lifecycle.clock else datetime.now(UTC))

    async def active_video_connection_for_scope(self, scope: Any, connection_id: str) -> CompanionGrant:
        """共有対象は同一Projectの有効なv3接続だけに限定する。"""
        async with self.factory() as db:
            row = await self._connection(db, connection_id, self.lifecycle._repo(db))
            if (row.contract_version != CONTRACT_VERSION_VIDEO or row.workspace_id != scope.workspace_id
                    or row.project_id != scope.project_id):
                raise _reject()
            return self._grant(row)

    async def saved_refmod_connection(self, scope: Any) -> str | None:
        """service principalに紐づく接続を現行状態で再認証する。"""
        async with self.factory() as db:
            rows = (await db.scalars(select(CompanionConnection).where(
                CompanionConnection.principal_id == scope.principal_id
            ))).all()
            if not rows:
                return None
            if len(rows) != 1:
                raise _reject()
            row = await self._connection(db, rows[0].id, self.lifecycle._repo(db))
            if (row.contract_version != CONTRACT_VERSION_VIDEO or row.principal_id != scope.principal_id
                    or row.workspace_id != scope.workspace_id or row.project_id != scope.project_id):
                raise _reject()
            return row.id

    async def video_connections_for_scope(self, scope: Any) -> list[CompanionGrant]:
        """同じProjectに属する有効なv3接続の安全な候補を取得する。"""
        async with self.factory() as db:
            rows = (await db.scalars(select(CompanionConnection).where(
                CompanionConnection.workspace_id == scope.workspace_id,
                CompanionConnection.project_id == scope.project_id,
                CompanionConnection.contract_version == CONTRACT_VERSION_VIDEO,
            ))).all()
            grants = []
            for row in rows:
                try:
                    valid = await self._connection(db, row.id, self.lifecycle._repo(db))
                except AuthenticationError:
                    continue
                if valid.video_pins:
                    grants.append(self._grant(valid))
            return grants

    def proof_digest(self, proof: str) -> str:
        return self.tokens.digest("cinegraph-connection-proof:" + proof)

    async def consume_attempt(self, connection_id: str) -> None:
        # 認証失敗も独立transactionで数える。API再起動/複数processでも上限を保持する。
        async with self.factory() as db:
            row = await db.scalar(select(CompanionConnection).where(CompanionConnection.id == connection_id).with_for_update())
            if row is None:
                return
            now = self.now()
            if row.rate_window_at is None or (now - _utc(row.rate_window_at)).total_seconds() >= 60:
                row.rate_window_at, row.rate_count = now, 0
            if row.rate_count >= self.rate_limit:
                raise CompanionRateLimited("companion rate limit exceeded")
            row.rate_count += 1
            await db.commit()

    async def _connection(self, db: Any, connection_id: str, repo: AuthPostgresRepository) -> CompanionConnection:
        row = await db.scalar(select(CompanionConnection).where(CompanionConnection.id == connection_id).with_for_update())
        if row is None or row.client_id != "cinegraph" or row.contract_version not in OPERATIONS_BY_VERSION or row.revoked_at is not None or _utc(row.expires_at) <= self.now():
            raise _reject()
        if not row.preset_pins or not isinstance(row.preset_pins, dict) or any(
            not isinstance(key, str) or not isinstance(value, str) or
            not re.fullmatch(r"pst_[A-Za-z0-9_-]{8,160}", key) or
            not re.fullmatch(r"psr_[A-Za-z0-9_-]{8,160}", value)
            for key, value in row.preset_pins.items()
        ):
            raise _reject()
        principal = await db.get(Principal, row.principal_id)
        if principal is None or principal.disabled or principal.principal_type != "service":
            raise _reject()
        # project roleだけでなくworkspace roleもworkerであることを固定する。
        try:
            workspace = await repo.resolve_membership(row.principal_id, row.workspace_id, None)
            project = await repo.resolve_membership(row.principal_id, row.workspace_id, row.project_id)
        except AuthenticationError as exc:
            raise _reject() from exc
        if workspace.role != MembershipRole.WORKER or project.role != MembershipRole.WORKER:
            raise _reject()
        return row

    @staticmethod
    def _grant(row: CompanionConnection) -> CompanionGrant:
        return CompanionGrant(row.id, row.principal_id, row.workspace_id, row.project_id, dict(row.preset_pins), row.contract_version, dict(row.video_pins or {}))

    async def _cap_expiry(self, db: Any, credentials: Any, row: CompanionConnection) -> Any:
        expiry = _utc(row.expires_at)
        access_expiry = min(_utc(credentials.access_expires_at), expiry)
        refresh_expiry = min(_utc(credentials.refresh_expires_at), expiry)
        session = await db.get(Session, credentials.session_id)
        record = await db.get(RefreshTokenRecord, credentials.refresh_token_hash)
        session.expires_at = session.access_expires_at = access_expiry
        session.refresh_expires_at = refresh_expiry
        record.expires_at = refresh_expiry
        return replace(credentials, access_expires_at=access_expiry, refresh_expires_at=refresh_expiry)

    async def issue(self, request: CompanionIssueRequest) -> tuple[Any, CompanionGrant]:
        async with self.factory() as db:
            repo = self.lifecycle._repo(db)
            row = await self._connection(db, request.connection_id, repo)
            if request.contract_version != row.contract_version:
                raise _reject()
            if not secrets.compare_digest(row.proof_hash, self.proof_digest(request.connection_proof)):
                raise _reject()
            credentials = await repo.issue(row.principal_id, row.workspace_id, row.project_id)
            db.add(CompanionSessionBinding(refresh_family_id=credentials.family_id,
                                          connection_id=row.id, connection_fingerprint=_fingerprint(row)))
            credentials = await self._cap_expiry(db, credentials, row)
            await db.commit()
            return credentials, self._grant(row)

    async def refresh(self, request: CompanionRefreshRequest) -> tuple[Any, CompanionGrant]:
        async with self.factory() as db:
            try:
                repo = self.lifecycle._repo(db)
                row = await self._connection(db, request.connection_id, repo)
                if request.contract_version != row.contract_version:
                    raise _reject()
                record = await db.get(RefreshTokenRecord, self.tokens.digest(request.refresh_token))
                binding = await db.get(CompanionSessionBinding, record.refresh_family_id) if record else None
                if binding is None or binding.connection_id != row.id or binding.connection_fingerprint != _fingerprint(row):
                    raise _reject()
                credentials = await repo.refresh(request.refresh_token)
                if (credentials.principal_id, credentials.workspace_id, credentials.project_id) != (
                    row.principal_id, row.workspace_id, row.project_id,
                ):
                    raise _reject()
                credentials = await self._cap_expiry(db, credentials, row)
                await db.commit()
                return credentials, self._grant(row)
            except Exception as exc:
                # 既存認証のrefresh再利用検出によるfamily失効をrollbackで消さない。
                if getattr(exc, "commit_required", False):
                    await db.commit()
                raise

    async def reject_reserved_principal(self, principal_id: str) -> None:
        async with self.factory() as db:
            await self._reject_reserved(db, principal_id)

    @staticmethod
    async def _reject_reserved(db: Any, principal_id: str) -> None:
        if await db.scalar(select(CompanionConnection.id).where(CompanionConnection.principal_id == principal_id)):
            raise _reject()

    async def reject_ordinary_refresh(self, token: str) -> None:
        async with self.factory() as db:
            record = await db.get(RefreshTokenRecord, self.tokens.digest(token))
            if record and await db.get(CompanionSessionBinding, record.refresh_family_id):
                raise _reject()
            if record:
                session = await db.get(Session, record.session_id)
                if session:
                    await self._reject_reserved(db, session.principal_id)

    async def access_grant(self, context: AuthContext) -> CompanionGrant | None:
        async with self.factory() as db:
            # Bindingが失われても専用principalの一般sessionへの降格を許可しない。
            binding = await db.get(CompanionSessionBinding, context.family_id) if context.family_id else None
            if binding is None:
                await self._reject_reserved(db, context.principal_id)
                return None
            row = await self._connection(db, binding.connection_id, self.lifecycle._repo(db))
            if binding.connection_fingerprint != _fingerprint(row) or context.scope.role != MembershipRole.WORKER:
                raise _reject()
            if (context.principal_id, context.scope.workspace_id, context.scope.project_id) != (
                row.principal_id, row.workspace_id, row.project_id,
            ):
                raise _reject()
            return self._grant(row)

    @staticmethod
    def require_preset(grant: CompanionGrant, preset: Any) -> None:
        if preset.revision_policy != "pinned" or grant.preset_pins.get(preset.preset_id) != preset.preset_revision_id:
            raise ScopeViolation("companion preset is not permitted")
