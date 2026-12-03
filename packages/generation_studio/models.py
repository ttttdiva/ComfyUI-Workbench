"""SQLAlchemy PostgreSQL 16 schema for the Foundation.

The model intentionally uses PostgreSQL-native JSONB and UUID-capable
transactions in production.  IDs exposed to clients are opaque Studio IDs;
database keys are kept internal and are never returned by the API directly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Identity,
    PrimaryKeyConstraint,
    String,
    SmallInteger,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative metadata used by Alembic and the async repository."""


class CreatedMixin:
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ScopeMixin:
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)


class Principal(Base, CreatedMixin):
    __tablename__ = "principals"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_type: Mapped[str] = mapped_column(String(20), nullable=False, default="human")
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    disabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    __table_args__ = (CheckConstraint("principal_type IN ('human','service')", name="ck_principal_type"),)


class RefreshTokenFamily(Base, CreatedMixin):
    __tablename__ = "refresh_token_families"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Session(Base, CreatedMixin):
    __tablename__ = "sessions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    refresh_family_id: Mapped[str] = mapped_column(ForeignKey("refresh_token_families.id", ondelete="CASCADE"), nullable=False)
    access_token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    # ``refresh_token_hash`` is retained as the current-generation index for
    # compatibility with the original foundation schema.  Rotation history is
    # persisted in ``refresh_token_records``; no plaintext token is ever
    # represented by the ORM.
    refresh_token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    workspace_id: Mapped[str | None] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    project_id: Mapped[str | None] = mapped_column(String(64))
    # Access and refresh credentials have independent lifetimes.  ``expires_at``
    # remains as a legacy alias used by older scope resolvers and is kept in
    # sync with ``access_expires_at`` by the auth repository.
    access_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    refresh_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    policy_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    private_consumer_grant: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_sessions_scope_id"),
        Index("ix_sessions_principal_active", "principal_id", "revoked_at"),
    )


class RefreshTokenRecord(Base, CreatedMixin):
    """Hash-only, append-oriented refresh-token rotation history.

    A record is deliberately keyed by the HMAC digest rather than by the
    credential itself.  Consumed rows are retained so a replay after a
    process restart can revoke the complete family instead of being treated
    as an unknown token.
    """

    __tablename__ = "refresh_token_records"

    token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    refresh_family_id: Mapped[str] = mapped_column(
        ForeignKey("refresh_token_families.id", ondelete="CASCADE"), nullable=False
    )
    generation: Mapped[int] = mapped_column(Integer, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        UniqueConstraint("token_hash", name="uq_refresh_token_records_hash"),
        Index("ix_refresh_token_records_session", "session_id", "generation"),
        Index("ix_refresh_token_records_family", "refresh_family_id", "generation"),
        CheckConstraint("generation >= 0", name="ck_refresh_token_records_generation"),
        CheckConstraint("token_hash ~ '^[a-f0-9]{64}$'", name="ck_refresh_token_records_hash"),
    )


class AuthRevocationReceipt(Base, CreatedMixin):
    """Durable, secret-free idempotency receipt for session/family revoke."""

    __tablename__ = "auth_revocation_receipts"

    receipt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    session_id: Mapped[str | None] = mapped_column(ForeignKey("sessions.id", ondelete="SET NULL"))
    family_id: Mapped[str | None] = mapped_column(
        ForeignKey("refresh_token_families.id", ondelete="SET NULL")
    )
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    project_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    revoked: Mapped[bool] = mapped_column(Boolean, nullable=False)
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reason: Mapped[str | None] = mapped_column(String(200))
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "principal_id",
            "workspace_id",
            "project_id",
            "action",
            "idempotency_key",
            name="uq_auth_revoke_scope_idempotency",
        ),
        CheckConstraint("action IN ('session','family')", name="ck_auth_revoke_action"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_auth_revoke_digest"),
        CheckConstraint("generation >= 0", name="ck_auth_revoke_generation"),
        Index("ix_auth_revoke_target", "action", "session_id", "family_id"),
        Index("ix_auth_revoke_principal", "principal_id", "created_at"),
    )


class PolicyVersion(Base, CreatedMixin):
    __tablename__ = "policy_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    policy_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (UniqueConstraint("workspace_id", "version", name="uq_policy_workspace_version"),)


class Workspace(Base, CreatedMixin):
    __tablename__ = "workspaces"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    policy_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)


class Project(Base, CreatedMixin):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    archived: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prompt_profile_rules_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    __table_args__ = (UniqueConstraint("workspace_id", "id", name="uq_projects_scope_id"),)


class WorkspaceMembership(Base, CreatedMixin):
    __tablename__ = "workspace_memberships"
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    policy_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    __table_args__ = (
        CheckConstraint("role IN ('owner','admin','editor','viewer','worker')", name="ck_workspace_role"),
    )


class CompanionConnection(Base, CreatedMixin):
    """承認済みCineGraph接続。秘密値はHMAC digestだけを保存する。"""

    __tablename__ = "companion_connections"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    client_id: Mapped[str] = mapped_column(String(32), nullable=False)
    contract_version: Mapped[str] = mapped_column(String(40), nullable=False, default="cinegraph-workbench-session/1", server_default="cinegraph-workbench-session/1")
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id"), nullable=False, unique=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    proof_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    preset_pins: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False)
    video_pins: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict, server_default="{}")
    credential_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rate_window_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"]),
        CheckConstraint("client_id = 'cinegraph'", name="ck_companion_client"),
        CheckConstraint("contract_version IN ('cinegraph-workbench-session/1','cinegraph-workbench-session/2','cinegraph-workbench-session/3')", name="ck_companion_contract"),
        CheckConstraint("credential_version > 0 AND rate_count >= 0", name="ck_companion_version_rate"),
        CheckConstraint("proof_hash ~ '^[a-f0-9]{64}$'", name="ck_companion_proof_hash"),
    )


class CompanionSessionBinding(Base, CreatedMixin):
    """既存refresh familyと承認済み接続の結合。独自token履歴は持たない。"""

    __tablename__ = "companion_session_bindings"
    refresh_family_id: Mapped[str] = mapped_column(
        ForeignKey("refresh_token_families.id", ondelete="CASCADE"), primary_key=True,
    )
    connection_id: Mapped[str] = mapped_column(ForeignKey("companion_connections.id"), nullable=False, index=True)
    connection_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)


class ProjectMembership(Base, CreatedMixin):
    __tablename__ = "project_memberships"
    principal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    project_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["principal_id", "workspace_id"], ["workspace_memberships.principal_id", "workspace_memberships.workspace_id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        CheckConstraint("role IN ('owner','admin','editor','viewer','worker')", name="ck_project_role"),
    )


class ProjectCreateIdempotency(Base, CreatedMixin):
    """Durable receipt for workspace project creation requests.

    Project creation is the one scoped create operation whose target project
    does not exist when the request starts, so the generic ``IdempotencyKey``
    row (which requires a project foreign key) cannot represent it.  Keep the
    key at the workspace/principal boundary and retain the request digest plus
    resulting project so a response-loss retry is safe across API workers.
    """

    __tablename__ = "project_create_idempotency"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint(
            "principal_id",
            "workspace_id",
            "key",
            name="uq_project_create_idempotency_scope_key",
        ),
        UniqueConstraint(
            "workspace_id",
            "project_id",
            "id",
            name="uq_project_create_idempotency_scope_id",
        ),
    )


class Asset(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "assets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(127), nullable=False)
    byte_size: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    duration_ms: Mapped[int | None] = mapped_column(Integer)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    thumbnail_key: Mapped[str | None] = mapped_column(String(512))
    poster_key: Mapped[str | None] = mapped_column(String(512))
    state: Mapped[str] = mapped_column(String(20), nullable=False, default="ready")
    source: Mapped[str] = mapped_column(String(40), nullable=False, default="upload")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    trashed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        # Every tenant-scoped asset reference uses this three-column key.  A
        # PostgreSQL composite foreign key must target a primary key or a
        # matching UNIQUE constraint; the global ``id`` primary key alone is
        # not sufficient for the workspace/project isolation boundary.
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_assets_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "checksum", name="uq_assets_scope_checksum"),
        CheckConstraint("byte_size >= 0", name="ck_assets_byte_size"),
        CheckConstraint("state IN ('uploading','ready','quarantined','trashed')", name="ck_assets_state"),
        Index("ix_assets_scope_created", "workspace_id", "project_id", "created_at"),
    )


class AssetDerivative(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "asset_derivatives"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parent_asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=False)
    derivative_asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=False)
    derivative_type: Mapped[str] = mapped_column(String(40), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "derivative_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
    )


class WorkflowDefinition(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "workflow_definitions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    capability_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    active_version_id: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        # This is a composite scope FK.  ``SET NULL`` would also null the
        # non-null workspace/project columns when a version is deleted, so a
        # version referenced as active is retained until the definition is
        # explicitly changed.
        ForeignKeyConstraint(["workspace_id", "project_id", "active_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_workflow_def_scope_id"),
    )


class WorkflowVersion(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "workflow_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    definition_id: Mapped[str] = mapped_column(ForeignKey("workflow_definitions.id", ondelete="CASCADE"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    definition_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    studio_definition_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    ui_source_ref: Mapped[str | None] = mapped_column(String(512))
    compiled_graph_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    compiled_graph_hash: Mapped[str | None] = mapped_column(String(64))
    compiler_version: Mapped[str] = mapped_column(String(80), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "definition_id"], ["workflow_definitions.workspace_id", "workflow_definitions.project_id", "workflow_definitions.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_workflow_version_scope_id"),
        UniqueConstraint("definition_id", "version", name="uq_workflow_definition_version"),
    )


class WorkflowCapability(Base, CreatedMixin):
    __tablename__ = "workflow_capabilities"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workflow_version_id: Mapped[str] = mapped_column(ForeignKey("workflow_versions.id", ondelete="CASCADE"), nullable=False)
    capability: Mapped[str] = mapped_column(String(120), nullable=False)
    available: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)


class IdempotencyKey(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "idempotency_keys"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="image_prompt")
    response_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_idempotency_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "key", name="uq_idempotency_scope_key"),
    )


class ExecutionManifest(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "execution_manifests"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    executor_kind: Mapped[str] = mapped_column(String(24), nullable=False, default="comfy", server_default="comfy")
    workflow_definition_id: Mapped[str | None] = mapped_column(ForeignKey("workflow_definitions.id", ondelete="RESTRICT"))
    workflow_version_id: Mapped[str | None] = mapped_column(ForeignKey("workflow_versions.id", ondelete="RESTRICT"))
    workflow_hash: Mapped[str | None] = mapped_column(String(64))
    compiled_graph_hash: Mapped[str | None] = mapped_column(String(64))
    compiler_version: Mapped[str | None] = mapped_column(String(80))
    provider_id: Mapped[str | None] = mapped_column(String(80))
    model_id: Mapped[str | None] = mapped_column(String(160))
    manifest_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    # Generate-time immutable revision/reference pin.  Kept as a nullable
    # JSONB extension so historical manifests remain byte-compatible.
    prompt_pin_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_definition_id"], ["workflow_definitions.workspace_id", "workflow_definitions.project_id", "workflow_definitions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_manifest_scope_id"),
        UniqueConstraint("workspace_id", "run_id", name="uq_manifest_scope_run"),
        CheckConstraint(
            "executor_kind IN ('comfy','remote_image','remote_video','local_media','local_image_tool')",
            name="ck_execution_manifest_executor_kind",
        ),
        CheckConstraint(
            "(executor_kind = 'comfy' AND workflow_definition_id IS NOT NULL AND workflow_version_id IS NOT NULL AND workflow_hash IS NOT NULL AND compiled_graph_hash IS NOT NULL AND compiler_version IS NOT NULL AND provider_id IS NULL AND model_id IS NULL) OR "
            "(executor_kind IN ('remote_image','remote_video') AND workflow_definition_id IS NULL AND workflow_version_id IS NULL AND workflow_hash IS NULL AND compiled_graph_hash IS NULL AND compiler_version IS NULL AND provider_id IS NOT NULL AND model_id IS NOT NULL) OR "
            "(executor_kind = 'local_media' AND workflow_definition_id IS NULL AND workflow_version_id IS NULL AND workflow_hash IS NULL AND compiled_graph_hash IS NULL AND compiler_version IS NULL AND provider_id IS NULL AND model_id IS NULL) OR "
            "(executor_kind = 'local_image_tool' AND workflow_definition_id IS NULL AND workflow_version_id IS NULL AND workflow_hash IS NULL AND compiled_graph_hash IS NULL AND compiler_version IS NULL AND provider_id IS NULL AND model_id IS NULL)",
            name="ck_execution_manifest_executor_refs",
        ),
        Index("ix_execution_manifests_executor_provider_model", "workspace_id", "project_id", "executor_kind", "provider_id", "model_id"),
    )


class Run(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    # Immutable, secret/path-scrubbed request snapshot used to hydrate
    # purpose-specific Queue/Gallery lineage after a process restart.
    request_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="draft")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    prompt_id: Mapped[str | None] = mapped_column(String(160), unique=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # MiniMax task handles are opaque provider ids up to 256 characters (the
    # wire contract's maximum); this is deliberately wider than worker/lease
    # identifiers and remains server-owned.
    provider_generation_id: Mapped[str | None] = mapped_column(String(256))
    # Server-owned remote provider receipt.  The task id is immutable once
    # bound for an attempt; state/deadline are updated only through fenced
    # repository primitives so a restarted worker can reconcile instead of
    # issuing a duplicate generation request.
    provider_generation_state: Mapped[str | None] = mapped_column(String(32))
    # 照会URLは公開Run/manifestに含めないworker専用のreceipt。
    provider_execution_receipt: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    provider_next_reconcile_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    output_pending: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    quarantine_reason: Mapped[str | None] = mapped_column(Text)
    manifest_id: Mapped[str | None] = mapped_column(ForeignKey("execution_manifests.id", ondelete="RESTRICT"))
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_id: Mapped[str] = mapped_column(ForeignKey("idempotency_keys.id", ondelete="RESTRICT"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "idempotency_id"], ["idempotency_keys.workspace_id", "idempotency_keys.project_id", "idempotency_keys.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_runs_scope_id"),
        CheckConstraint("request_digest ~ '^[0-9a-f]{64}$'", name="ck_runs_request_digest"),
        CheckConstraint("status IN ('draft','queued','claimed','running','output_pending','succeeded','failed','cancelled','quarantined')", name="ck_runs_status"),
        CheckConstraint(
            "provider_generation_state IS NULL OR provider_generation_state IN "
            "('submitting','submit_uncertain','queued','submitted','processing','succeeded','failed','cancelled')",
            name="ck_runs_provider_generation_state",
        ),
        Index("ix_runs_queue", "workspace_id", "project_id", "status", "created_at"),
        Index("ix_runs_creation_artifact_pin", "workspace_id", "project_id", request_json["creation_artifact_pin"]["artifact_id"].as_string()),
        Index("ix_runs_prompt_artifact_pin", "workspace_id", "project_id", request_json["prompt_pin"]["artifact_id"].as_string()),
        Index("ix_runs_assistant_artifact", "workspace_id", "project_id", request_json["assistant_artifact_id"].as_string()),
        Index(
            "ix_runs_provider_reconcile_due",
            "workspace_id",
            "project_id",
            "provider_next_reconcile_at",
            postgresql_where=(provider_next_reconcile_at.is_not(None)),
        ),
    )

    @property
    def next_reconcile_at(self) -> datetime | None:
        """Compatibility alias for callers using the shorter state name."""

        return self.provider_next_reconcile_at

    @next_reconcile_at.setter
    def next_reconcile_at(self, value: datetime | None) -> None:
        self.provider_next_reconcile_at = value


class RunAttempt(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "run_attempts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="claimed")
    worker_id: Mapped[str | None] = mapped_column(String(160))
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt_id: Mapped[str | None] = mapped_column(String(160))
    error_code: Mapped[str | None] = mapped_column(String(80))
    error_detail: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="CASCADE"),
        UniqueConstraint("run_id", "attempt_number", name="uq_run_attempt_number"),
    )


class RunLease(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "run_leases"
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True)
    worker_id: Mapped[str] = mapped_column(String(160), nullable=False)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False)
    lease_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="CASCADE"),
    )


class RunEvent(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "run_events"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sequence: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False, unique=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str | None] = mapped_column(String(24))
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="CASCADE"),
        Index("ix_run_events_scope_sequence", "workspace_id", "project_id", "sequence"),
    )


class OutboxEvent(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "outbox_events"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    sequence: Mapped[int] = mapped_column(BigInteger, Identity(), nullable=False, unique=True)
    aggregate_type: Mapped[str] = mapped_column(String(40), nullable=False)
    aggregate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    __table_args__ = (ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),)


class Output(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "outputs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=False)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="RESTRICT"), nullable=False)
    stage_run_id: Mapped[str | None] = mapped_column(String(64))
    manifest_id: Mapped[str] = mapped_column(ForeignKey("execution_manifests.id", ondelete="RESTRICT"), nullable=False)
    source_output_id: Mapped[str | None] = mapped_column(ForeignKey("outputs.id", ondelete="RESTRICT"))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str | None] = mapped_column(String(32))
    winner: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[str | None] = mapped_column(Text)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "stage_run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "source_output_id"], ["outputs.workspace_id", "outputs.project_id", "outputs.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_outputs_scope_id"),
        CheckConstraint("decision IS NULL OR decision IN ('Good','Maybe','Needs Revision','Reject','Favorite','Winner')", name="ck_output_decision"),
    )


class OutputVersion(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "output_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1.0")
    output_id: Mapped[str] = mapped_column(ForeignKey("outputs.id", ondelete="RESTRICT"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    decision: Mapped[str | None] = mapped_column(String(32))
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_id"], ["outputs.workspace_id", "outputs.project_id", "outputs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_output_versions_scope_id"),
        UniqueConstraint("output_id", "version", name="uq_output_version"),
        CheckConstraint("schema_version = '1.0'", name="ck_output_version_schema"),
        CheckConstraint("decision IS NULL OR decision IN ('Good','Maybe','Needs Revision','Reject','Favorite','Winner')", name="ck_output_decision"),
        CheckConstraint("immutable = TRUE", name="ck_output_version_immutable"),
    )


class StructuredCommandRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "structured_commands"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    command_type: Mapped[str] = mapped_column(String(80), nullable=False)
    constraints_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    return_mode: Mapped[str] = mapped_column(String(20), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1.0")
    input_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    receipt_id: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_commands_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_command_idempotency"),
        CheckConstraint("return_mode IN ('json','redirect','sse')", name="ck_command_return_mode"),
        CheckConstraint("status IN ('draft','accepted','rejected','executing','completed','expired')", name="ck_command_status"),
        CheckConstraint("schema_version = '1.0'", name="ck_command_schema_version"),
    )


class StructuredCommandRef(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "structured_command_refs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    command_id: Mapped[str] = mapped_column(ForeignKey("structured_commands.id", ondelete="CASCADE"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ref_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "command_id"], ["structured_commands.workspace_id", "structured_commands.project_id", "structured_commands.id"], ondelete="CASCADE"),
        UniqueConstraint("command_id", "source_type", "source_ref_version_id", name="uq_command_ref"),
        CheckConstraint("source_type IN ('asset','output_version','identity_version','pattern_version')", name="ck_command_source_type"),
    )


# ---------------------------------------------------------------------------
# Core Image tables.  These rows are immutable/versioned and every scoped
# reference carries the workspace/project composite foreign key.  Public API
# identifiers remain opaque strings; the database never stores provider paths
# or raw ComfyUI graphs in these tables.


class CharacterIdentityPackRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "character_identity_packs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    latest_version_id: Mapped[str | None] = mapped_column(String(64))
    successor_pack_id: Mapped[str | None] = mapped_column(String(64))
    references_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "latest_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "successor_pack_id"], ["character_identity_packs.workspace_id", "character_identity_packs.project_id", "character_identity_packs.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_identity_pack_scope_id"),
        CheckConstraint("status IN ('draft','published','archived')", name="ck_identity_pack_status"),
    )


class CharacterIdentityVersionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "character_identity_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pack_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    references_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    traits_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    must_preserve_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    may_vary_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    avoid_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    negative_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    lora_asset_id: Mapped[str | None] = mapped_column(String(64))
    strategy_profile_id: Mapped[str | None] = mapped_column(String(64))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    successor_version_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pack_id"], ["character_identity_packs.workspace_id", "character_identity_packs.project_id", "character_identity_packs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "lora_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "successor_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_identity_version_scope_id"),
        UniqueConstraint("pack_id", "version", name="uq_identity_pack_version"),
        CheckConstraint("status IN ('draft','published','rejected')", name="ck_identity_version_status"),
        CheckConstraint("immutable = TRUE", name="ck_identity_version_immutable"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_identity_version_checksum"),
    )


class IdentityStrategyProfileRecord(Base, CreatedMixin, ScopeMixin):
    """Versioned semantic adapter/model/workflow strategy for an identity.

    Slot assignments, compatibility evidence, and calibration results remain
    JSONB because their shape is provider/workflow-specific; all enclosing
    rows and references are still scope-bound and checksum-pinned.
    """

    __tablename__ = "identity_strategy_profiles"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    identity_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    adapter_id: Mapped[str] = mapped_column(String(120), nullable=False)
    model_id: Mapped[str] = mapped_column(String(160), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    compatibility_status: Mapped[str] = mapped_column(String(24), nullable=False, default="unverified")
    compatibility_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    reference_strength: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    slot_assignments_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    calibration_status: Mapped[str] = mapped_column(String(24), nullable=False, default="unverified")
    calibration_results_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    # Immutable typed Calibration/Compatibility Matrix projection.  The
    # normalized calibration_evidence table is the row-level authority; this
    # compact snapshot lets strategy hydration enforce publishability after a
    # process restart without reconstructing provider state.
    calibration_evidence_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    negative_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    lora_asset_id: Mapped[str | None] = mapped_column(String(64))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    calibrated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "identity_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "lora_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_identity_strategy_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "identity_version_id", "version", name="uq_identity_strategy_version"),
        CheckConstraint("compatibility_status IN ('unverified','verified','incompatible','blocked')", name="ck_identity_strategy_compatibility"),
        CheckConstraint("calibration_status IN ('unverified','pending','verified','failed','blocked')", name="ck_identity_strategy_calibration"),
        CheckConstraint("jsonb_typeof(calibration_evidence_json) = 'array'", name="ck_identity_strategy_calibration_evidence"),
        CheckConstraint("reference_strength >= 0 AND reference_strength <= 1", name="ck_identity_strategy_strength"),
        CheckConstraint("immutable = TRUE", name="ck_identity_strategy_immutable"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_identity_strategy_checksum"),
    )


class PatternRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "patterns"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    latest_version_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "latest_version_id"], ["pattern_versions.workspace_id", "pattern_versions.project_id", "pattern_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pattern_scope_id"),
    )


class PatternVersionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pattern_versions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pattern_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    definition_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    source_type: Mapped[str | None] = mapped_column(String(24))
    source_asset_id: Mapped[str | None] = mapped_column(String(64))
    source_output_version_id: Mapped[str | None] = mapped_column(String(64))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pattern_id"], ["patterns.workspace_id", "patterns.project_id", "patterns.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "source_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "source_output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pattern_version_scope_id"),
        UniqueConstraint("pattern_id", "version", name="uq_pattern_version"),
        CheckConstraint("source_type IS NULL OR source_type IN ('asset','output_version')", name="ck_pattern_source_type"),
        CheckConstraint("immutable = TRUE", name="ck_pattern_version_immutable"),
    )


class PatternSetRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pattern_sets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    pattern_version_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    ordering_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    keep_change_preview_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pattern_set_scope_id"),
        CheckConstraint("status IN ('draft','published')", name="ck_pattern_set_status"),
    )


class RenderProfileRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "render_profiles"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    required_models_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    required_custom_nodes_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    capability_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification: Mapped[str] = mapped_column(String(20), nullable=False, default="unverified")
    evidence_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    # Durable typed image selection → workflow hash crosswalk.  Informational
    # capability evidence cannot serve as execution authority.
    image_execution_binding_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_render_profile_scope_id"),
        CheckConstraint("verification IN ('unverified','verified','blocked')", name="ck_render_profile_verification"),
        CheckConstraint("enabled = FALSE OR verification = 'verified'", name="ck_render_profile_enabled_verified"),
        CheckConstraint("image_execution_binding_json IS NULL OR jsonb_typeof(image_execution_binding_json) = 'object'", name="ck_render_profile_image_binding_object"),
    )


class RenderProfileImageBindingRecord(Base, CreatedMixin, ScopeMixin):
    """One immutable server-owned image selection/workflow crosswalk per profile."""

    __tablename__ = "render_profile_image_bindings"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    image_model_selection_id: Mapped[str] = mapped_column(String(176), nullable=False)
    image_model_descriptor_id: Mapped[str] = mapped_column(String(176), nullable=False)
    image_selection_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    provider_model_id: Mapped[str] = mapped_column(String(240), nullable=False)
    model_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    executor_kind: Mapped[str] = mapped_column(String(24), nullable=False, default="comfy")
    workflow_definition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    compiled_graph_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    compiler_version: Mapped[str] = mapped_column(String(80), nullable=False)
    selection_capability_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    required_capability_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    required_model_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    required_custom_nodes_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    binding_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "render_profile_id"], ["render_profiles.workspace_id", "render_profiles.project_id", "render_profiles.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_definition_id"], ["workflow_definitions.workspace_id", "workflow_definitions.project_id", "workflow_definitions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "render_profile_id", name="uq_render_profile_image_binding_profile"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_render_profile_image_binding_idempotency"),
        CheckConstraint("executor_kind = 'comfy'", name="ck_render_profile_image_binding_executor"),
        CheckConstraint("jsonb_typeof(image_selection_json) = 'object'", name="ck_render_profile_image_binding_selection"),
        CheckConstraint("binding_checksum ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_checksum"),
        CheckConstraint("model_checksum IS NULL OR model_checksum ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_model_checksum"),
        CheckConstraint("workflow_hash ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_workflow_hash"),
        CheckConstraint("compiled_graph_hash ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_compiled_hash"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_request_digest"),
        CheckConstraint("immutable = TRUE", name="ck_render_profile_image_binding_immutable"),
    )


class CalibrationEvidenceRecord(Base, CreatedMixin, ScopeMixin):
    """Durable typed calibration/compatibility matrix evidence."""

    __tablename__ = "calibration_evidence"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1", server_default="1")
    strategy_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    strategy_profile_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    identity_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    identity_version_checksum: Mapped[str | None] = mapped_column(String(64))
    pattern_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pattern_version_checksum: Mapped[str | None] = mapped_column(String(64))
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    render_profile_binding_checksum: Mapped[str | None] = mapped_column(String(64))
    image_model_selection_id: Mapped[str] = mapped_column(String(176), nullable=False)
    image_model_descriptor_id: Mapped[str] = mapped_column(String(176), nullable=False)
    workflow_definition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_key: Mapped[str] = mapped_column(String(160), nullable=False)
    workflow_definition_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    compiled_graph_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    model_checksum: Mapped[str | None] = mapped_column(String(64))
    reference_mode: Mapped[str] = mapped_column(String(80), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    success: Mapped[bool | None] = mapped_column(Boolean)
    score: Mapped[float | None] = mapped_column(Float)
    dimensions_json: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False, default=dict)
    seed: Mapped[int | None] = mapped_column(BigInteger)
    output_checksum: Mapped[str | None] = mapped_column(String(64))
    run_id: Mapped[str | None] = mapped_column(String(64))
    manifest_id: Mapped[str | None] = mapped_column(String(64))
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    output_asset_id: Mapped[str | None] = mapped_column(String(64))
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    evidence_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "strategy_profile_id"], ["identity_strategy_profiles.workspace_id", "identity_strategy_profiles.project_id", "identity_strategy_profiles.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "identity_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pattern_version_id"], ["pattern_versions.workspace_id", "pattern_versions.project_id", "pattern_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "render_profile_id"], ["render_profiles.workspace_id", "render_profiles.project_id", "render_profiles.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_definition_id"], ["workflow_definitions.workspace_id", "workflow_definitions.project_id", "workflow_definitions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_calibration_evidence_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_calibration_evidence_idempotency"),
        Index("ix_calibration_evidence_matrix", "workspace_id", "project_id", "identity_version_id", "pattern_version_id", "render_profile_id"),
        Index("ix_calibration_evidence_run", "workspace_id", "project_id", "run_id"),
        Index(
            "uq_calibration_evidence_matrix_cell",
            "workspace_id",
            "project_id",
            "strategy_profile_id",
            "identity_version_id",
            "pattern_version_id",
            "render_profile_id",
            "image_model_selection_id",
            "image_model_descriptor_id",
            "workflow_definition_id",
            "workflow_version_id",
            "workflow_key",
            "reference_mode",
            text("COALESCE(model_checksum, '')"),
            text("COALESCE(seed, -1)"),
            unique=True,
        ),
        CheckConstraint("status IN ('measured','estimated','unmeasured')", name="ck_calibration_evidence_status"),
        CheckConstraint("schema_version = '1'", name="ck_calibration_evidence_schema_version"),
        CheckConstraint("strategy_profile_checksum IS NULL OR strategy_profile_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_strategy_checksum"),
        CheckConstraint("success IS NULL OR status <> 'unmeasured'", name="ck_calibration_evidence_unmeasured_success"),
        CheckConstraint("score IS NULL OR (score >= 0 AND score <= 1)", name="ck_calibration_evidence_score"),
        CheckConstraint("jsonb_typeof(dimensions_json) = 'object'", name="ck_calibration_evidence_dimensions"),
        CheckConstraint("seed IS NULL OR seed >= 0", name="ck_calibration_evidence_seed"),
        CheckConstraint("identity_version_checksum IS NULL OR identity_version_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_identity_checksum"),
        CheckConstraint("pattern_version_checksum IS NULL OR pattern_version_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_pattern_checksum"),
        CheckConstraint("render_profile_binding_checksum IS NULL OR render_profile_binding_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_profile_checksum"),
        CheckConstraint("model_checksum IS NULL OR model_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_model_checksum"),
        CheckConstraint("workflow_definition_hash ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_workflow_hash"),
        CheckConstraint("compiled_graph_hash ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_compiled_hash"),
        CheckConstraint("output_checksum IS NULL OR output_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_output_checksum"),
        CheckConstraint("output_checksum IS NULL OR output_version_id IS NOT NULL OR output_asset_id IS NOT NULL", name="ck_calibration_evidence_output_ref"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_request_digest"),
        CheckConstraint("evidence_checksum ~ '^[a-f0-9]{64}$'", name="ck_calibration_evidence_checksum"),
        CheckConstraint("immutable = TRUE", name="ck_calibration_evidence_immutable"),
        CheckConstraint("status <> 'measured' OR (run_id IS NOT NULL AND success IS NOT NULL AND seed IS NOT NULL AND model_checksum IS NOT NULL AND identity_version_checksum IS NOT NULL AND pattern_version_checksum IS NOT NULL AND render_profile_binding_checksum IS NOT NULL)", name="ck_calibration_evidence_measured_receipt"),
        CheckConstraint("status <> 'estimated' OR (success IS NOT NULL AND output_checksum IS NULL AND run_id IS NULL AND manifest_id IS NULL AND output_version_id IS NULL AND output_asset_id IS NULL)", name="ck_calibration_evidence_estimated_no_receipt"),
        CheckConstraint("status <> 'unmeasured' OR (success IS NULL AND score IS NULL AND seed IS NULL AND output_checksum IS NULL AND run_id IS NULL AND manifest_id IS NULL AND output_version_id IS NULL AND output_asset_id IS NULL AND dimensions_json = '{}'::jsonb)", name="ck_calibration_evidence_unmeasured_empty"),
    )

    @property
    def calibration_id(self) -> str:
        """Domain-facing alias for the durable row primary key."""

        return self.id

    @property
    def measurement_status(self) -> str:
        """Compatibility spelling for API/database adapters."""

        return self.status

    @measurement_status.setter
    def measurement_status(self, value: str) -> None:
        self.status = value

    @property
    def workflow_hash(self) -> str:
        return self.workflow_definition_hash

    @workflow_hash.setter
    def workflow_hash(self, value: str) -> None:
        self.workflow_definition_hash = value


class ComposePlanRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "compose_plans"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    identity_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pattern_version_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    seeds: Mapped[list[int]] = mapped_column(JSONB, nullable=False, default=list)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    negative_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # Immutable resolved image execution authority copied from RenderProfile.
    image_execution_binding_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True), nullable=True)
    identity_version_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    strategy_profile_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    strategy_profile_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pattern_version_checksums_json: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb"))
    execution_binding_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    principal_id: Mapped[str | None] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    request_digest: Mapped[str | None] = mapped_column(String(64), nullable=True)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "identity_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "render_profile_id"], ["render_profiles.workspace_id", "render_profiles.project_id", "render_profiles.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "strategy_profile_id"], ["identity_strategy_profiles.workspace_id", "identity_strategy_profiles.project_id", "identity_strategy_profiles.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_compose_plan_scope_id"),
        CheckConstraint("immutable = TRUE", name="ck_compose_plan_immutable"),
        CheckConstraint("image_execution_binding_json IS NULL OR jsonb_typeof(image_execution_binding_json) = 'object'", name="ck_compose_plan_image_binding_object"),
        CheckConstraint("pattern_version_checksums_json IS NOT NULL AND jsonb_typeof(pattern_version_checksums_json) = 'object'", name="ck_compose_plan_pattern_checksums_object"),
        CheckConstraint("identity_version_checksum IS NULL OR identity_version_checksum ~ '^[a-f0-9]{64}$'", name="ck_compose_plan_identity_checksum"),
        CheckConstraint("strategy_profile_checksum IS NULL OR strategy_profile_checksum ~ '^[a-f0-9]{64}$'", name="ck_compose_plan_strategy_checksum"),
        CheckConstraint("execution_binding_checksum IS NULL OR execution_binding_checksum ~ '^[a-f0-9]{64}$'", name="ck_compose_plan_binding_checksum"),
        CheckConstraint("request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'", name="ck_compose_plan_request_digest"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_compose_plan_principal_idempotency"),
    )


class BatchRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "core_batches"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    compose_plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    identity_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pattern_version_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    seeds: Mapped[list[int]] = mapped_column(JSONB, nullable=False, default=list)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    request_digest: Mapped[str | None] = mapped_column(String(64), nullable=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "compose_plan_id"], ["compose_plans.workspace_id", "compose_plans.project_id", "compose_plans.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "identity_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_core_batch_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_core_batch_idempotency"),
        CheckConstraint("request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'", name="ck_core_batch_request_digest"),
    )
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)


class BatchItemRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "core_batch_items"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(64), nullable=False)
    identity_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pattern_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    stable_prompt_id: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_id: Mapped[str] = mapped_column(String(64), nullable=False)
    output_version_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    output_asset_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "batch_id"], ["core_batches.workspace_id", "core_batches.project_id", "core_batches.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_core_batch_item_scope_id"),
    )


class EvaluationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "evaluations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_id: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str] = mapped_column(String(32), nullable=False)
    score: Mapped[float | None] = mapped_column()
    reason: Mapped[str] = mapped_column(String(2000), nullable=False)
    dimensions_json: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False, default=dict)
    tags_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    winner: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    evaluator_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    # Compare/Evaluation durable lineage.  The flattened source columns above
    # remain canonical for legacy rows; these JSONB snapshots are additive and
    # nullable/defaulted so upgrading an existing database does not rewrite or
    # invalidate historical evaluations.
    source_snapshot_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    source_snapshots_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    compare_id: Mapped[str | None] = mapped_column(String(64))
    contact_sheet_id: Mapped[str | None] = mapped_column(String(64))
    winner_gallery_id: Mapped[str | None] = mapped_column(String(64))
    comparison_checksum: Mapped[str | None] = mapped_column(String(64))
    expected_comparison_checksum: Mapped[str | None] = mapped_column(String(64))
    receipt_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_evaluation_scope_id"),
        CheckConstraint("decision IN ('Good','Maybe','Needs Revision','Reject','Favorite','Winner')", name="ck_evaluation_decision"),
        CheckConstraint("source_snapshot_json IS NULL OR jsonb_typeof(source_snapshot_json) = 'object'", name="ck_evaluation_source_snapshot_object"),
        CheckConstraint("jsonb_typeof(source_snapshots_json) = 'array'", name="ck_evaluation_source_snapshots_array"),
        CheckConstraint("comparison_checksum IS NULL OR comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_evaluation_comparison_checksum"),
        CheckConstraint("expected_comparison_checksum IS NULL OR expected_comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_evaluation_expected_comparison_checksum"),
        CheckConstraint("request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'", name="ck_evaluation_request_digest"),
        CheckConstraint("comparison_checksum IS NULL OR expected_comparison_checksum IS NULL OR comparison_checksum = expected_comparison_checksum", name="ck_evaluation_expected_checksum_match"),
        Index("ix_evaluations_compare_scope_created", "workspace_id", "project_id", "compare_id", "created_at"),
    )


class RevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "revisions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    parent_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    child_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    change_type: Mapped[str] = mapped_column(String(24), nullable=False)
    diff_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    parent_manifest_id: Mapped[str | None] = mapped_column(String(64))
    child_manifest_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str | None] = mapped_column(String(256), nullable=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "child_run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "child_manifest_id"], ["execution_manifests.workspace_id", "execution_manifests.project_id", "execution_manifests.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "idempotency_key", name="uq_revision_reroll_idempotency"),
    )


class GalleryItemRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "gallery_items"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    asset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    run_id: Mapped[str | None] = mapped_column(String(64))
    pattern_version_id: Mapped[str | None] = mapped_column(String(64))
    identity_version_id: Mapped[str | None] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(32), nullable=False, default="final")
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str | None] = mapped_column(String(32))
    winner: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pattern_version_id"], ["pattern_versions.workspace_id", "pattern_versions.project_id", "pattern_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "identity_version_id"], ["character_identity_versions.workspace_id", "character_identity_versions.project_id", "character_identity_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_gallery_scope_id"),
        Index("ix_gallery_items_scope_created", "workspace_id", "project_id", "created_at", "id"),
        CheckConstraint("decision IS NULL OR decision IN ('Good','Maybe','Needs Revision','Reject','Favorite','Winner')", name="ck_gallery_decision"),
    )


class ContactSheetRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "contact_sheets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    gallery_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    group_by: Mapped[str] = mapped_column(String(32), nullable=False)
    pattern_version_id: Mapped[str | None] = mapped_column(String(64))
    asset_id: Mapped[str | None] = mapped_column(String(64))
    # Optional durable linkage to the Compare set created from this sheet;
    # historical ContactSheet rows remain valid when it is NULL.
    compare_id: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pattern_version_id"], ["pattern_versions.workspace_id", "pattern_versions.project_id", "pattern_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "compare_id"], ["comparison_sets.workspace_id", "comparison_sets.project_id", "comparison_sets.id"], ondelete="SET NULL", name="fk_contact_sheet_compare"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_contact_sheet_scope_id"),
    )


class ComparisonSetRecord(Base, CreatedMixin, ScopeMixin):
    """Durable ordered Compare set and its immutable source snapshots."""

    __tablename__ = "comparison_sets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    gallery_ids_json: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    source_snapshots_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    group_by: Mapped[str] = mapped_column(String(32), nullable=False, default="pattern", server_default="pattern")
    comparison_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    # The principal/idempotency tuple is persisted so a fresh API process can
    # replay a create request without relying on its disposable Core cache.
    # Historical Compare rows predate this column and therefore retain NULL
    # values until a subsequent mutation creates a new durable projection.
    principal_id: Mapped[str | None] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"))
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    contact_sheet_id: Mapped[str | None] = mapped_column(String(64))
    winner_gallery_id: Mapped[str | None] = mapped_column(String(64))
    winner_source_snapshot_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_comparison_set_scope_id"),
        # PostgreSQL permits multiple NULL values, so historical rows without
        # an idempotency key remain valid while new rows are principal-bound.
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_comparison_set_principal_idempotency"),
        CheckConstraint("jsonb_typeof(gallery_ids_json) = 'array' AND jsonb_array_length(gallery_ids_json) >= 2", name="ck_comparison_set_gallery_ids"),
        CheckConstraint("jsonb_typeof(source_snapshots_json) = 'array' AND jsonb_array_length(source_snapshots_json) >= 2", name="ck_comparison_set_source_snapshots"),
        CheckConstraint("group_by IN ('pattern','seed','stage')", name="ck_comparison_set_group_by"),
        CheckConstraint("comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_set_checksum"),
        CheckConstraint("request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'", name="ck_comparison_set_request_digest"),
        CheckConstraint("(idempotency_key IS NULL AND request_digest IS NULL) OR (idempotency_key IS NOT NULL AND request_digest IS NOT NULL)", name="ck_comparison_set_idempotency_pair"),
        CheckConstraint("immutable = TRUE", name="ck_comparison_set_immutable"),
        CheckConstraint("winner_gallery_id IS NULL OR winner_gallery_id ~ '^gal_[A-Za-z0-9_-]{8,160}$'", name="ck_comparison_set_winner_gallery"),
        CheckConstraint("winner_source_snapshot_json IS NULL OR jsonb_typeof(winner_source_snapshot_json) = 'object'", name="ck_comparison_set_winner_snapshot"),
        Index("ix_comparison_sets_scope_created", "workspace_id", "project_id", "created_at"),
        Index("ix_comparison_sets_scope_checksum", "workspace_id", "project_id", "comparison_checksum"),
    )


class ComparisonSourceSnapshotRecord(Base, CreatedMixin, ScopeMixin):
    """Normalized immutable source rows for Compare restart/hydration paths."""

    __tablename__ = "comparison_source_snapshots"

    compare_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    ordinal: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_id: Mapped[str] = mapped_column(String(64), nullable=False)
    gallery_id: Mapped[str | None] = mapped_column(String(64))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    backing_asset_id: Mapped[str | None] = mapped_column(String(64))
    backing_asset_checksum: Mapped[str | None] = mapped_column(String(64))
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    pipeline_output_id: Mapped[str | None] = mapped_column(String(64))
    run_id: Mapped[str | None] = mapped_column(String(64))
    stage_id: Mapped[str | None] = mapped_column(String(64))
    stage_index: Mapped[int | None] = mapped_column(SmallInteger)
    manifest_id: Mapped[str | None] = mapped_column(String(64))
    pattern_version_id: Mapped[str | None] = mapped_column(String(64))
    # Canonical semantic checksum of a pinned PatternVersion.  This is kept
    # beside (rather than replacing) the source checksum because a Gallery
    # output's canonical source may be an Asset/OutputVersion while its
    # pattern lineage is an independent immutable reference.
    pattern_version_checksum: Mapped[str | None] = mapped_column(String(64))
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "compare_id"], ["comparison_sets.workspace_id", "comparison_sets.project_id", "comparison_sets.id"], ondelete="CASCADE", name="fk_comparison_snapshot_set"),
        # Compare/API contracts allow up to 1000 candidates; SmallInteger is
        # still ample, but the old <256 check silently contradicted that wire
        # limit.  Migration 0036 widens the guard for existing databases.
        CheckConstraint("ordinal >= 0 AND ordinal < 1000", name="ck_comparison_snapshot_ordinal"),
        CheckConstraint("source_type IN ('asset','output_version','stage','pattern_version')", name="ck_comparison_snapshot_source_type"),
        CheckConstraint("gallery_id IS NULL OR gallery_id ~ '^gal_[A-Za-z0-9_-]{8,160}$'", name="ck_comparison_snapshot_gallery_id"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_snapshot_checksum"),
        CheckConstraint("backing_asset_checksum IS NULL OR backing_asset_checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_snapshot_backing_checksum"),
        CheckConstraint("pattern_version_checksum IS NULL OR pattern_version_checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_snapshot_pattern_checksum"),
        CheckConstraint("(backing_asset_id IS NULL) = (backing_asset_checksum IS NULL)", name="ck_comparison_snapshot_backing_pair"),
        CheckConstraint("immutable = TRUE", name="ck_comparison_snapshot_immutable"),
        UniqueConstraint("workspace_id", "project_id", "compare_id", "ordinal", name="uq_comparison_snapshot_scope_ordinal"),
        Index("ix_comparison_snapshots_scope_source", "workspace_id", "project_id", "source_type", "source_id"),
    )


class CompareWinnerReceiptRecord(Base, CreatedMixin, ScopeMixin):
    """Append-only/idempotent durable Compare winner receipt."""

    __tablename__ = "comparison_winner_receipts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    compare_id: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluator_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    gallery_ids_json: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    source_snapshots_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    comparison_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    expected_comparison_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    winner_gallery_id: Mapped[str] = mapped_column(String(64), nullable=False)
    winner_checksum: Mapped[str | None] = mapped_column(String(64))
    winner_source_snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluation_id: Mapped[str | None] = mapped_column(String(64))
    contact_sheet_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    decision_sequence: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "compare_id"], ["comparison_sets.workspace_id", "comparison_sets.project_id", "comparison_sets.id"], ondelete="RESTRICT", name="fk_compare_receipt_set"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_compare_receipt_scope_id"),
        # Idempotency is owned by the evaluator principal.  The previous
        # workspace/project-only uniqueness allowed one user's hashed key to
        # collide with another user's replay and is intentionally removed by
        # migration 0036.
        UniqueConstraint("evaluator_principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_compare_receipt_principal_idempotency"),
        UniqueConstraint("workspace_id", "project_id", "compare_id", "decision_sequence", name="uq_compare_receipt_sequence"),
        CheckConstraint("jsonb_typeof(gallery_ids_json) = 'array'", name="ck_compare_receipt_gallery_ids"),
        CheckConstraint("jsonb_typeof(source_snapshots_json) = 'array'", name="ck_compare_receipt_source_snapshots"),
        CheckConstraint("jsonb_typeof(winner_source_snapshot_json) = 'object'", name="ck_compare_receipt_winner_snapshot"),
        CheckConstraint("comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_checksum"),
        CheckConstraint("expected_comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_expected_checksum"),
        CheckConstraint("winner_checksum IS NULL OR winner_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_winner_checksum"),
        CheckConstraint("comparison_checksum = expected_comparison_checksum", name="ck_compare_receipt_checksum_match"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_request_digest"),
        CheckConstraint("decision_sequence >= 1", name="ck_compare_receipt_sequence"),
        CheckConstraint("immutable = TRUE", name="ck_compare_receipt_immutable"),
        Index("ix_compare_receipts_scope_created", "workspace_id", "project_id", "created_at"),
        Index("ix_compare_receipts_scope_compare", "workspace_id", "project_id", "compare_id", "created_at"),
    )


# LLM Prompt Assistant durability tables.  These rows deliberately store
# versioned inputs and typed JSON output rather than provider-specific raw
# prompts/graphs.  The API only exposes the opaque ids below and enforces the
# same workspace/project composite scope as Core Image.


class SystemInstructionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_system_instructions"
    id: Mapped[str] = mapped_column(String(64))
    media: Mapped[str] = mapped_column(String(16), nullable=False)
    # ``media`` is the storage medium, not the prompt contract.  H3 base and
    # H3 reference both live in the video medium but are different immutable
    # asset families.  Both discriminators are intentionally explicit: a
    # missing value must fail at the ORM/database boundary rather than being
    # guessed from storage media.
    asset_family: Mapped[str] = mapped_column(String(32), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    body: Mapped[str] = mapped_column(Text, nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_llm_system_instructions_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "asset_family", "version", name="uq_llm_system_instruction_version"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_system_instruction_scope_id"),
    )


class FewShotSetRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_few_shot_sets"
    id: Mapped[str] = mapped_column(String(64))
    media: Mapped[str] = mapped_column(String(16), nullable=False)
    asset_family: Mapped[str] = mapped_column(String(32), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    examples_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_llm_few_shot_sets_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "asset_family", "version", name="uq_llm_few_shot_version"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_few_shot_scope_id"),
    )


class OutputFormatRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_output_formats"
    id: Mapped[str] = mapped_column(String(64))
    media: Mapped[str] = mapped_column(String(16), nullable=False)
    asset_family: Mapped[str] = mapped_column(String(32), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    schema_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_llm_output_formats_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "asset_family", "version", name="uq_llm_output_format_version"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_output_format_scope_id"),
    )


# Prompt Knowledge is deliberately separate from the generic system/few-shot/
# output-format assets above.  A knowledge guide has a stable identity (the
# ``PromptGuideRecord.id``) and append-only checksum-pinned revisions.  The
# content is server-owned semantic text; it never carries a path, credential,
# provider payload, or raw workflow graph.
class PromptKnowledgeProfileRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "prompt_knowledge_profiles"
    id: Mapped[str] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    generic_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    current_revision_id: Mapped[str | None] = mapped_column(String(64))
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_prompt_knowledge_profiles_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_prompt_knowledge_profile_scope_id"),
        CheckConstraint("length(trim(label)) > 0", name="ck_prompt_knowledge_profile_label"),
    )


class PromptKnowledgeProfileRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "prompt_knowledge_profile_revisions"
    id: Mapped[str] = mapped_column(String(64))
    profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    generic_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    guide_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_prompt_knowledge_profile_revisions_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "profile_id"], ["prompt_knowledge_profiles.workspace_id", "prompt_knowledge_profiles.project_id", "prompt_knowledge_profiles.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_revision_id"], ["prompt_knowledge_profile_revisions.workspace_id", "prompt_knowledge_profile_revisions.project_id", "prompt_knowledge_profile_revisions.id"], ondelete="RESTRICT", name="fk_prompt_knowledge_profile_revision_parent_scope"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_prompt_knowledge_profile_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "profile_id", "revision", name="uq_prompt_knowledge_profile_revision_number"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_prompt_knowledge_profile_revision_checksum"),
    )


class PromptGuideRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "prompt_guides"
    id: Mapped[str] = mapped_column(String(64))
    profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(128))
    generic_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    current_revision_id: Mapped[str | None] = mapped_column(String(64))
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_prompt_guides_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "profile_id"], ["prompt_knowledge_profiles.workspace_id", "prompt_knowledge_profiles.project_id", "prompt_knowledge_profiles.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_prompt_guide_scope_id"),
        CheckConstraint("(generic_only = TRUE AND model_id IS NULL) OR (generic_only = FALSE AND model_id IS NOT NULL)", name="ck_prompt_guide_target"),
    )


class PromptGuideRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "prompt_guide_revisions"
    id: Mapped[str] = mapped_column(String(64))
    guide_id: Mapped[str] = mapped_column(String(64), nullable=False)
    profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    model_id: Mapped[str | None] = mapped_column(String(128))
    generic_only: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", "id", name="pk_prompt_guide_revisions_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "guide_id"], ["prompt_guides.workspace_id", "prompt_guides.project_id", "prompt_guides.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "profile_id"], ["prompt_knowledge_profiles.workspace_id", "prompt_knowledge_profiles.project_id", "prompt_knowledge_profiles.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_revision_id"], ["prompt_guide_revisions.workspace_id", "prompt_guide_revisions.project_id", "prompt_guide_revisions.id"], ondelete="RESTRICT", name="fk_prompt_guide_revision_parent_scope"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_prompt_guide_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "guide_id", "revision", name="uq_prompt_guide_revision_number"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_prompt_guide_revision_checksum"),
        CheckConstraint("length(trim(content)) > 0", name="ck_prompt_guide_revision_content"),
        CheckConstraint("(generic_only = TRUE AND model_id IS NULL) OR (generic_only = FALSE AND model_id IS NOT NULL)", name="ck_prompt_guide_revision_target"),
    )


class PromptGenerationJobRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_prompt_generation_jobs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    @property
    def auth_session_id(self) -> str | None:
        return self.session_id

    @auth_session_id.setter
    def auth_session_id(self, value: str | None) -> None:
        self.session_id = value

    media: Mapped[str] = mapped_column(String(16), nullable=False)
    # ``purpose`` is the durable discriminator for the prompt contract.  It
    # must survive an API/worker restart rather than being inferred from the
    # media field (H3 jobs are video media but have an H3-specific purpose).
    # Keep the server default in lock-step with 0004/0016 so legacy direct
    # inserts remain readable while all application writes pass the explicit
    # validated value.
    purpose: Mapped[str] = mapped_column(
        String(32), nullable=False, default="image_prompt", server_default="image_prompt"
    )
    request_text: Mapped[str] = mapped_column(Text, nullable=False)
    request_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    provider_id: Mapped[str] = mapped_column(String(48), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    system_instruction_id: Mapped[str] = mapped_column(String(64), nullable=False)
    few_shot_set_id: Mapped[str] = mapped_column(String(64), nullable=False)
    output_format_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # Optional Prompt Knowledge lineage.  The guide is resolved by the
    # server-owned knowledge store before a job is queued; clients never get
    # to substitute guide body/checksum values directly.
    knowledge_profile_id: Mapped[str | None] = mapped_column(String(64))
    guide_id: Mapped[str | None] = mapped_column(String(64))
    guide_revision_id: Mapped[str | None] = mapped_column(String(64))
    guide_checksum: Mapped[str | None] = mapped_column(String(64))
    guide_provenance_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    # Added by 0005_atomic_confirm_and_lineage; this was previously omitted
    # from the ORM even though llm.py persists it for provider cancellation.
    provider_generation_id: Mapped[str | None] = mapped_column(String(160))
    # Native Museのsession、送信境界とツール結果。秘密値や入力本文は保存しない。
    muse_native_state: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    output_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(64))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # Public VideoJob attempts are one-based.  A newly queued run has no
    # worker claim yet, but its durable job receipt still reports attempt 1;
    # the shared Run increments from zero to one at claim time.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_owner: Mapped[str | None] = mapped_column(String(160))
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claimed_by: Mapped[str | None] = mapped_column(String(160))
    recovered_from: Mapped[str | None] = mapped_column(String(160))
    recovering: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    recovery_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cancellation_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_recovered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "system_instruction_id"], ["llm_system_instructions.workspace_id", "llm_system_instructions.project_id", "llm_system_instructions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "few_shot_set_id"], ["llm_few_shot_sets.workspace_id", "llm_few_shot_sets.project_id", "llm_few_shot_sets.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_format_id"], ["llm_output_formats.workspace_id", "llm_output_formats.project_id", "llm_output_formats.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_job_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_llm_job_idempotency"),
        CheckConstraint(
            "purpose IN ('image_prompt','manga_plan','video_prompt','improve_prompt','h3_base','h3_reference',"
            "'canvas_plan','text','image','video','audio')",
            name="ck_llm_job_purpose",
        ),
        CheckConstraint(
            "media IN ('image','video','improve','canvas')",
            name="ck_llm_job_media",
        ),
        CheckConstraint(
            "(media = 'image' AND purpose IN ('image_prompt','manga_plan')) OR "
            "(media = 'improve' AND purpose = 'improve_prompt') OR "
            "(media = 'video' AND purpose IN ('video_prompt','h3_base','h3_reference')) OR "
            "(media = 'canvas' AND purpose IN ('canvas_plan','text','image','video','audio'))",
            name="ck_llm_job_media_purpose",
        ),
    )


class PromptDraftRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_prompt_drafts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    current_revision_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="preview")
    # Nullable additive metadata for the project-scoped Create artifact
    # switcher.  Semantic prompt content remains in immutable revisions.
    label: Mapped[str | None] = mapped_column(String(160), nullable=True)
    input_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "job_id"], ["llm_prompt_generation_jobs.workspace_id", "llm_prompt_generation_jobs.project_id", "llm_prompt_generation_jobs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "current_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_llm_draft_current_revision_scope"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_draft_scope_id"),
    )


class PromptRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_prompt_revisions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    draft_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    output_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    # Workstream 1 typed creative revision.  ``output_json`` remains the
    # legacy PromptOutput snapshot; these nullable columns let image/video
    # assistant edits migrate additively without rewriting old rows.
    canonical_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    canonical_checksum: Mapped[str | None] = mapped_column(String(64))
    assistant_proposal_id: Mapped[str | None] = mapped_column(String(64))
    provider_id: Mapped[str] = mapped_column(String(48), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    system_instruction_version: Mapped[int] = mapped_column(Integer, nullable=False)
    few_shot_version: Mapped[int] = mapped_column(Integer, nullable=False)
    output_format_version: Mapped[int] = mapped_column(Integer, nullable=False)
    system_instruction_version_id: Mapped[str | None] = mapped_column(String(64))
    few_shot_set_version_id: Mapped[str | None] = mapped_column(String(64))
    output_format_version_id: Mapped[str | None] = mapped_column(String(64))
    knowledge_profile_id: Mapped[str | None] = mapped_column(String(64))
    guide_id: Mapped[str | None] = mapped_column(String(64))
    guide_revision_id: Mapped[str | None] = mapped_column(String(64))
    guide_checksum: Mapped[str | None] = mapped_column(String(64))
    guide_provenance_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    asset_checksums_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    input_checksum: Mapped[str | None] = mapped_column(String(64))
    snapshot_status: Mapped[str] = mapped_column(String(16), nullable=False, default="ready")
    snapshot_repair_reason: Mapped[str | None] = mapped_column(String(256))
    reuse_source_revision_id: Mapped[str | None] = mapped_column(String(64))
    context_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "draft_id"], ["llm_prompt_drafts.workspace_id", "llm_prompt_drafts.project_id", "llm_prompt_drafts.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_llm_revision_parent_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "reuse_source_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_llm_revision_reuse_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "system_instruction_version_id"], ["llm_system_instructions.workspace_id", "llm_system_instructions.project_id", "llm_system_instructions.id"], ondelete="RESTRICT", name="fk_llm_revision_system_asset_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "few_shot_set_version_id"], ["llm_few_shot_sets.workspace_id", "llm_few_shot_sets.project_id", "llm_few_shot_sets.id"], ondelete="RESTRICT", name="fk_llm_revision_few_shot_asset_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_format_version_id"], ["llm_output_formats.workspace_id", "llm_output_formats.project_id", "llm_output_formats.id"], ondelete="RESTRICT", name="fk_llm_revision_output_asset_scope"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "draft_id", "revision", name="uq_llm_revision_number_scope"),
        CheckConstraint("snapshot_status IN ('ready','blocked')", name="ck_llm_revision_snapshot_status"),
        CheckConstraint(
            "snapshot_status = 'blocked' OR ("
            "system_instruction_version_id IS NOT NULL AND "
            "few_shot_set_version_id IS NOT NULL AND "
            "output_format_version_id IS NOT NULL AND "
            "input_checksum ~ '^[a-f0-9]{64}$' AND "
            "(asset_checksums_json->>'system') ~ '^[a-f0-9]{64}$' AND "
            "(asset_checksums_json->>'few_shot') ~ '^[a-f0-9]{64}$' AND "
            "(asset_checksums_json->>'output_format') ~ '^[a-f0-9]{64}$')",
            name="ck_llm_revision_snapshot_complete",
        ),
    )


class AssistantSessionRecord(Base, CreatedMixin, ScopeMixin):
    """Durable assistant chat session scoped to one artifact."""

    __tablename__ = "assistant_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(64), nullable=False)
    started_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    started_revision_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    summary_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    context_compaction_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_session_scope_id"),
        CheckConstraint("status IN ('active','archived')", name="ck_assistant_session_status"),
        CheckConstraint("summary_revision >= 0", name="ck_assistant_session_summary_revision"),
        CheckConstraint("started_revision_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_session_started_checksum"),
        Index("ix_assistant_session_artifact", "workspace_id", "project_id", "artifact_id", "created_at"),
    )


class AssistantTurnRecord(Base, CreatedMixin, ScopeMixin):
    """Full secret-free user/assistant turn transcript."""

    __tablename__ = "assistant_turns"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    changed_fields_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    preserved_fields_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    token_count: Mapped[int | None] = mapped_column(Integer)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "session_id"], ["assistant_sessions.workspace_id", "assistant_sessions.project_id", "assistant_sessions.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_turn_scope_id"),
        CheckConstraint("role IN ('user','assistant','system')", name="ck_assistant_turn_role"),
        CheckConstraint("token_count IS NULL OR token_count >= 0", name="ck_assistant_turn_token_count"),
        Index("ix_assistant_turn_session_created", "workspace_id", "project_id", "session_id", "created_at"),
    )


class EditProposalRecord(Base, CreatedMixin, ScopeMixin):
    """Immutable assistant patch/proposal and explicit apply state."""

    __tablename__ = "assistant_edit_proposals"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_id: Mapped[str] = mapped_column(String(64), nullable=False)
    base_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    base_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    base_revision_number: Mapped[int | None] = mapped_column(Integer)
    proposed_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    patch_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    proposal_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    apply_idempotency_key: Mapped[str | None] = mapped_column(String(256))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="proposed")
    applied_revision_id: Mapped[str | None] = mapped_column(String(64))
    applied_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "session_id"], ["assistant_sessions.workspace_id", "assistant_sessions.project_id", "assistant_sessions.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_proposal_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "session_id", "idempotency_key", name="uq_assistant_proposal_idempotency"),
        # ``applying`` is a durable reservation state.  The apply operation
        # enters this state before the Canvas revision/receipt transaction and
        # reconciles it to ``applied`` (or back to ``proposed`` on a safe
        # retry).  Keeping the transitional state in the database constraint
        # prevents a crash between reservation and receipt reconciliation from
        # creating an invalid proposal row.
        CheckConstraint("status IN ('proposed','applying','applied','discarded')", name="ck_assistant_proposal_status"),
        CheckConstraint("base_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_proposal_base_checksum"),
        CheckConstraint("proposal_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_proposal_checksum"),
        Index("ix_assistant_proposal_artifact_created", "workspace_id", "project_id", "artifact_id", "created_at"),
    )


class WorkflowProposalRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_workflow_proposals"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    draft_id: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt_revision_id: Mapped[str | None] = mapped_column(String(64))
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    operation: Mapped[str] = mapped_column(String(16), nullable=False, default="generate")
    context_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    context_checksum: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    # The semantic proposal snapshot is immutable and always checksum-pinned;
    # a nullable checksum would permit a confirm request to bypass the
    # optimistic-concurrency guard after a restart.
    proposal_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    semantic_diff_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    named_inputs_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    reference_bindings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="preview")
    confirm_idempotency_key: Mapped[str | None] = mapped_column(String(256))
    confirmed_by: Mapped[str | None] = mapped_column(String(64))
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rejection_reason: Mapped[str | None] = mapped_column(String(500))
    applied_compose_id: Mapped[str | None] = mapped_column(String(64))
    applied_batch_id: Mapped[str | None] = mapped_column(String(64))
    applied_run_id: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "draft_id"], ["llm_prompt_drafts.workspace_id", "llm_prompt_drafts.project_id", "llm_prompt_drafts.id"], ondelete="RESTRICT", name="fk_llm_proposal_draft_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "prompt_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_llm_proposal_revision_scope"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_llm_proposal_parent_scope"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_llm_proposal_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "proposal_checksum", name="uq_llm_proposal_checksum_scope"),
    )


class LLMProviderRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_provider_models"
    id: Mapped[str] = mapped_column(String(96), primary_key=True)
    provider_id: Mapped[str] = mapped_column(String(48), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    capabilities_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "provider_id", "model_id", name="uq_llm_provider_model_scope"),
    )


class LLMEventRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "llm_events"
    sequence: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        Index("ix_llm_events_scope_sequence", "workspace_id", "project_id", "sequence"),
    )


# MiniMax H3 Assistant lineage.  The exact provider prompt remains plain text
# at the edge; these records retain only typed plan content, checksums, and
# verified WorkflowProposal lineage.  Every foreign key carries the composite
# workspace/project scope to prevent cross-tenant opaque-ID adoption.
class H3GuideRevisionRecord(Base, CreatedMixin):
    __tablename__ = "h3_guide_revisions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    guide_type: Mapped[str] = mapped_column(String(16), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(128), nullable=False)
    source_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    retrieved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    __table_args__ = (
        UniqueConstraint("id", name="uq_h3_guide_revision_id"),
        CheckConstraint("guide_type IN ('base','reference')", name="ck_h3_guide_type"),
        CheckConstraint("status IN ('active','superseded')", name="ck_h3_guide_status"),
    )


class H3PlanJobRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_plan_jobs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    mode: Mapped[str | None] = mapped_column(String(8))
    natural_request: Mapped[str] = mapped_column(Text, nullable=False)
    edit_instruction_ja: Mapped[str | None] = mapped_column(Text)
    base_revision_id: Mapped[str | None] = mapped_column(String(64))
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    workflow_controls_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    provider_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    guide_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    generic_job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # Immutable pin to the parent Project Video PromptRevision when an H3
    # plan is launched from a canonical creation artifact.  These columns are
    # additive/nullable so legacy standalone and pre-pin rows remain readable,
    # while mutation guards reject a linked row that has no pin.
    prompt_draft_revision_id: Mapped[str | None] = mapped_column(String(64))
    prompt_draft_revision_checksum: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    error_code: Mapped[str | None] = mapped_column(String(64))
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    reuse_source_revision_id: Mapped[str | None] = mapped_column(String(64))
    # Public VideoJob attempts are one-based.  Keep the DB default aligned
    # with the migration/check constraint so a directly inserted queued row
    # cannot violate the durable contract before the first worker claim.
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    lease_owner: Mapped[str | None] = mapped_column(String(64))
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["guide_revision_id"], ["h3_guide_revisions.id"], ondelete="RESTRICT", name="fk_h3_job_guide"),
        ForeignKeyConstraint(["workspace_id", "project_id", "generic_job_id"], ["llm_prompt_generation_jobs.workspace_id", "llm_prompt_generation_jobs.project_id", "llm_prompt_generation_jobs.id"], ondelete="RESTRICT", name="fk_h3_job_generic"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["h3_plans.workspace_id", "h3_plans.project_id", "h3_plans.id"], ondelete="RESTRICT", name="fk_h3_job_plan", deferrable=True, initially="DEFERRED"),
        ForeignKeyConstraint(["workspace_id", "project_id", "prompt_draft_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_h3_job_prompt_draft_revision"),
        ForeignKeyConstraint(["workspace_id", "project_id", "reuse_source_revision_id"], ["h3_revisions.workspace_id", "h3_revisions.project_id", "h3_revisions.id"], ondelete="RESTRICT", name="fk_h3_job_reuse_revision"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_job_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_h3_job_idempotency"),
        CheckConstraint("kind IN ('base','reference')", name="ck_h3_job_kind"),
        CheckConstraint("purpose IN ('h3_base','h3_reference')", name="ck_h3_job_purpose"),
        CheckConstraint("status IN ('queued','running','succeeded','failed','cancelled')", name="ck_h3_job_status"),
        CheckConstraint("(prompt_draft_revision_id IS NULL) = (prompt_draft_revision_checksum IS NULL)", name="ck_h3_job_prompt_draft_revision_pin_pair"),
        CheckConstraint("prompt_draft_revision_checksum IS NULL OR prompt_draft_revision_checksum ~ '^[a-f0-9]{64}$'", name="ck_h3_job_prompt_draft_revision_checksum"),
    )


class H3PlanRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_plans"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False)
    provider_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    guide_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    natural_request: Mapped[str] = mapped_column(Text, nullable=False)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    workflow_controls_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    content_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    prompt_pair_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    last_edit_instruction_ja: Mapped[str | None] = mapped_column(Text)
    change_summary_ja: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    current_revision_id: Mapped[str | None] = mapped_column(String(64))
    generic_job_id: Mapped[str | None] = mapped_column(String(64))
    prompt_draft_id: Mapped[str | None] = mapped_column(String(64))
    # Server-authored PromptDraft current-revision pin.  Null is valid for
    # standalone H3 and historical linked rows, but a linked mutation must
    # fail closed until an explicit new plan establishes a pin.
    prompt_draft_revision_id: Mapped[str | None] = mapped_column(String(64))
    prompt_draft_revision_checksum: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["guide_revision_id"], ["h3_guide_revisions.id"], ondelete="RESTRICT", name="fk_h3_plan_guide"),
        ForeignKeyConstraint(["workspace_id", "project_id", "generic_job_id"], ["llm_prompt_generation_jobs.workspace_id", "llm_prompt_generation_jobs.project_id", "llm_prompt_generation_jobs.id"], ondelete="RESTRICT", name="fk_h3_plan_generic"),
        ForeignKeyConstraint(["workspace_id", "project_id", "prompt_draft_id"], ["llm_prompt_drafts.workspace_id", "llm_prompt_drafts.project_id", "llm_prompt_drafts.id"], ondelete="RESTRICT", name="fk_h3_plan_draft"),
        ForeignKeyConstraint(["workspace_id", "project_id", "prompt_draft_revision_id"], ["llm_prompt_revisions.workspace_id", "llm_prompt_revisions.project_id", "llm_prompt_revisions.id"], ondelete="RESTRICT", name="fk_h3_plan_prompt_draft_revision"),
        ForeignKeyConstraint(["workspace_id", "project_id", "current_revision_id"], ["h3_revisions.workspace_id", "h3_revisions.project_id", "h3_revisions.id"], ondelete="RESTRICT", name="fk_h3_plan_current_revision", deferrable=True, initially="DEFERRED"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_plan_scope_id"),
        CheckConstraint("kind IN ('base','reference')", name="ck_h3_plan_kind"),
        CheckConstraint("status IN ('draft','previewed','validated','applied','rejected')", name="ck_h3_plan_status"),
        CheckConstraint("(prompt_draft_revision_id IS NULL) = (prompt_draft_revision_checksum IS NULL)", name="ck_h3_plan_prompt_draft_revision_pin_pair"),
        CheckConstraint("prompt_draft_revision_checksum IS NULL OR prompt_draft_revision_checksum ~ '^[a-f0-9]{64}$'", name="ck_h3_plan_prompt_draft_revision_checksum"),
    )


class H3PreviewRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_previews"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    exact_output: Mapped[str] = mapped_column(Text, nullable=False)
    internal_plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    guide_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_state: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["h3_plans.workspace_id", "h3_plans.project_id", "h3_plans.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_preview_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "plan_id", "idempotency_key", name="uq_h3_preview_idempotency"),
    )


class H3ValidationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_validations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    preview_id: Mapped[str] = mapped_column(String(64), nullable=False)
    valid: Mapped[bool] = mapped_column(Boolean, nullable=False)
    errors_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    guide_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    validator_version: Mapped[str] = mapped_column(String(64), nullable=False)
    validated_plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    validated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "preview_id"], ["h3_previews.workspace_id", "h3_previews.project_id", "h3_previews.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_validation_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "preview_id", "idempotency_key", name="uq_h3_validation_idempotency"),
    )


class H3RevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_revisions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    preview_id: Mapped[str | None] = mapped_column(String(64))
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    content_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    prompt_pair_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    edit_instruction_ja: Mapped[str | None] = mapped_column(Text)
    change_summary_ja: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    exact_output: Mapped[str] = mapped_column(Text, nullable=False)
    output_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    provider_id: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    guide_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    reuse_source_revision_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["h3_plans.workspace_id", "h3_plans.project_id", "h3_plans.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "preview_id"], ["h3_previews.workspace_id", "h3_previews.project_id", "h3_previews.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_revision_id"], ["h3_revisions.workspace_id", "h3_revisions.project_id", "h3_revisions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "reuse_source_revision_id"], ["h3_revisions.workspace_id", "h3_revisions.project_id", "h3_revisions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "plan_id", "revision", name="uq_h3_revision_number_scope"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "plan_id", "idempotency_key", name="uq_h3_revision_idempotency"),
    )


class H3ApplicationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "h3_applications"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_selector_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_proposal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    proposal_checksum: Mapped[str | None] = mapped_column(String(64))
    semantic_diff_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    named_inputs_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    reference_bindings_json: Mapped[dict[str, str]] = mapped_column(JSONB, nullable=False, default=dict)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    workflow_controls_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="awaiting_confirmation")
    run_id: Mapped[str | None] = mapped_column(String(64))
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    confirm_idempotency_key: Mapped[str | None] = mapped_column(String(256))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "revision_id"], ["h3_revisions.workspace_id", "h3_revisions.project_id", "h3_revisions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "workflow_proposal_id"], ["llm_workflow_proposals.workspace_id", "llm_workflow_proposals.project_id", "llm_workflow_proposals.id"], ondelete="RESTRICT", name="fk_h3_application_proposal"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT", name="fk_h3_application_run"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_application_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "revision_id", "idempotency_key", name="uq_h3_application_idempotency"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "revision_id", "idempotency_key", name="uq_h3_application_principal_idempotency"),
    )


class H3DirectorDraftRecord(Base, CreatedMixin, ScopeMixin):
    """Canonical autosaved H3 Director intent; never an immutable revision."""

    __tablename__ = "h3_director_drafts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    draft_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_h3_director_draft_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", name="uq_h3_director_draft_scope_principal"),
        CheckConstraint("schema_version >= 1", name="ck_h3_director_draft_schema_version"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_h3_director_draft_checksum"),
    )


# ---------------------------------------------------------------------------
# Semantic Production Canvas and Mini-Agent Skill metadata
# ---------------------------------------------------------------------------


class Canvas(Base, CreatedMixin, ScopeMixin):
    """Durable semantic production workspace header.

    Canvas graph mutations are persisted as :class:`CanvasRevision` rows.  A
    canvas therefore owns only the optimistic-concurrency pointer and the
    mutable title/brief projection; the graph itself is never rewritten in
    place.  All references carry the workspace/project scope used by the
    rest of Generation Studio.
    """

    __tablename__ = "canvases"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    brief: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    current_revision_id: Mapped[str | None] = mapped_column(String(64))
    current_revision_checksum: Mapped[str | None] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        # The revision table points back to this scoped key.  ``use_alter``
        # keeps metadata-driven creates acyclic while migration 0019 adds the
        # pointer FK after both tables exist.
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "current_revision_id"],
            ["canvas_revisions.workspace_id", "canvas_revisions.project_id", "canvas_revisions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_current_revision_scope",
            use_alter=True,
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_canvas_scope_id"),
        CheckConstraint("status IN ('draft','active','completed','archived')", name="ck_canvas_status"),
        CheckConstraint(
            "current_revision_checksum IS NULL OR current_revision_checksum ~ '^[a-f0-9]{64}$'",
            name="ck_canvas_current_revision_checksum",
        ),
        Index("ix_canvases_scope_principal_updated", "workspace_id", "project_id", "principal_id", "updated_at"),
    )


class CanvasRevision(Base, CreatedMixin, ScopeMixin):
    """Immutable semantic graph snapshot for a :class:`Canvas`."""

    __tablename__ = "canvas_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    canvas_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    parent_revision_id: Mapped[str | None] = mapped_column(String(64))
    graph_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    change_summary_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by: Mapped[str] = mapped_column(String(16), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["canvas_id"], ["canvases.id"], ondelete="CASCADE", name="fk_canvas_revision_canvas"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "canvas_id"],
            ["canvases.workspace_id", "canvases.project_id", "canvases.id"],
            ondelete="CASCADE",
            name="fk_canvas_revision_canvas_scope",
        ),
        ForeignKeyConstraint(
            ["parent_revision_id"],
            ["canvas_revisions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_revision_parent",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "parent_revision_id"],
            ["canvas_revisions.workspace_id", "canvas_revisions.project_id", "canvas_revisions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_revision_parent_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_canvas_revision_scope_id"),
        UniqueConstraint("canvas_id", "revision", name="uq_canvas_revision_number"),
        UniqueConstraint("canvas_id", "checksum", name="uq_canvas_revision_checksum"),
        CheckConstraint("revision >= 1", name="ck_canvas_revision_number"),
        CheckConstraint("created_by IN ('user','agent','system')", name="ck_canvas_revision_created_by"),
        CheckConstraint("immutable = TRUE", name="ck_canvas_revision_immutable"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_canvas_revision_checksum_format"),
        Index("ix_canvas_revisions_scope_revision", "workspace_id", "project_id", "canvas_id", "revision"),
    )


class CanvasLayout(Base, ScopeMixin):
    """Mutable display layout kept separate from semantic revisions."""

    __tablename__ = "canvas_layouts"

    canvas_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    layout_revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    layout_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["canvas_id"], ["canvases.id"], ondelete="CASCADE", name="fk_canvas_layout_canvas"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "canvas_id"],
            ["canvases.workspace_id", "canvases.project_id", "canvases.id"],
            ondelete="CASCADE",
            name="fk_canvas_layout_canvas_scope",
        ),
        CheckConstraint("layout_revision >= 1", name="ck_canvas_layout_revision"),
        Index("ix_canvas_layouts_scope_updated", "workspace_id", "project_id", "updated_at"),
    )


class CanvasAction(Base, CreatedMixin, ScopeMixin):
    """Append-oriented typed action receipt and optimistic-concurrency result."""

    __tablename__ = "canvas_actions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    canvas_id: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_type: Mapped[str] = mapped_column(String(16), nullable=False)
    action_type: Mapped[str] = mapped_column(String(64), nullable=False)
    request_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    base_revision_id: Mapped[str | None] = mapped_column(String(64))
    base_revision_checksum: Mapped[str | None] = mapped_column(String(64))
    result_revision_id: Mapped[str | None] = mapped_column(String(64))
    result_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(128))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["canvas_id"], ["canvases.id"], ondelete="CASCADE", name="fk_canvas_action_canvas"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "canvas_id"],
            ["canvases.workspace_id", "canvases.project_id", "canvases.id"],
            ondelete="CASCADE",
            name="fk_canvas_action_canvas_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "base_revision_id"],
            ["canvas_revisions.workspace_id", "canvas_revisions.project_id", "canvas_revisions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_action_base_revision_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "result_revision_id"],
            ["canvas_revisions.workspace_id", "canvas_revisions.project_id", "canvas_revisions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_action_result_revision_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_canvas_action_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_canvas_action_idempotency"),
        CheckConstraint("actor_type IN ('user','agent','system')", name="ck_canvas_action_actor_type"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_canvas_action_request_digest"),
        CheckConstraint(
            "base_revision_checksum IS NULL OR base_revision_checksum ~ '^[a-f0-9]{64}$'",
            name="ck_canvas_action_base_revision_checksum",
        ),
        CheckConstraint("status <> ''", name="ck_canvas_action_status"),
        Index("ix_canvas_actions_scope_created", "workspace_id", "project_id", "canvas_id", "created_at"),
    )


class CanvasEvent(Base, CreatedMixin, ScopeMixin):
    """Append-only SSE/activity event for a Canvas."""

    __tablename__ = "canvas_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    canvas_id: Mapped[str] = mapped_column(String(64), nullable=False)
    action_id: Mapped[str | None] = mapped_column(String(64))
    node_id: Mapped[str | None] = mapped_column(String(64))
    sequence: Mapped[int] = mapped_column(BigInteger, nullable=False)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["canvas_id"], ["canvases.id"], ondelete="CASCADE", name="fk_canvas_event_canvas"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "canvas_id"],
            ["canvases.workspace_id", "canvases.project_id", "canvases.id"],
            ondelete="CASCADE",
            name="fk_canvas_event_canvas_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "action_id"],
            ["canvas_actions.workspace_id", "canvas_actions.project_id", "canvas_actions.id"],
            ondelete="RESTRICT",
            name="fk_canvas_event_action_scope",
        ),
        UniqueConstraint("canvas_id", "sequence", name="uq_canvas_event_sequence"),
        Index("ix_canvas_events_canvas_sequence", "canvas_id", "sequence"),
    )


class SkillDefinition(Base, CreatedMixin):
    """Global Mini-Agent ``SKILL.md`` identity and latest-version pointer."""

    __tablename__ = "skill_definitions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(120), nullable=False)
    latest_version_id: Mapped[str | None] = mapped_column(String(64))
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(
            ["latest_version_id"],
            ["skill_versions.id"],
            ondelete="RESTRICT",
            name="fk_skill_definition_latest_version",
            use_alter=True,
        ),
        UniqueConstraint("name", name="uq_skill_definition_name"),
        Index("ix_skill_definitions_enabled_name", "enabled", "name"),
    )


class SkillVersion(Base, CreatedMixin):
    """Immutable content-addressed Skill version and resource manifest."""

    __tablename__ = "skill_versions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    definition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    frontmatter_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    body_text: Mapped[str] = mapped_column(Text, nullable=False)
    resource_manifest_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["definition_id"], ["skill_definitions.id"], ondelete="CASCADE", name="fk_skill_version_definition"),
        UniqueConstraint("definition_id", "version", name="uq_skill_version_number"),
        UniqueConstraint("definition_id", "content_sha256", name="uq_skill_version_content"),
        CheckConstraint("version >= 1", name="ck_skill_version_number"),
        CheckConstraint("content_sha256 ~ '^[a-f0-9]{64}$'", name="ck_skill_version_content_sha256"),
        CheckConstraint("immutable = TRUE", name="ck_skill_version_immutable"),
        Index("ix_skill_versions_definition_version", "definition_id", "version"),
    )


# ---------------------------------------------------------------------------
# Three-stage Pipeline persistence
# ---------------------------------------------------------------------------

class PipelinePlanRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_plans"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pattern_ref_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    stage_contracts_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    plan_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pipeline_plan_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_pipeline_plan_idempotency"),
        CheckConstraint("plan_checksum ~ '^[a-f0-9]{64}$'", name="ck_pipeline_plan_checksum"),
    )


class PipelineSourceRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_sources"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    ref_type: Mapped[str] = mapped_column(String(32), nullable=False)
    ref_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "ref_type", "ref_id", name="uq_pipeline_source_scope_ref"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_pipeline_source_checksum"),
    )


class PipelineRunRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_id: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_run_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    request_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    identity_ref_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    run_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_owner: Mapped[str | None] = mapped_column(String(64))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pipeline_id"], ["pipeline_plans.workspace_id", "pipeline_plans.project_id", "pipeline_plans.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pipeline_run_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_pipeline_run_idempotency"),
        CheckConstraint("request_checksum ~ '^[a-f0-9]{64}$'", name="ck_pipeline_run_checksum"),
    )


class PipelineStageRunRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_stage_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage_index: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    stage_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_owner: Mapped[str | None] = mapped_column(String(64))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pipeline_run_id"], ["pipeline_runs.workspace_id", "pipeline_runs.project_id", "pipeline_runs.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pipeline_stage_scope_id"),
        UniqueConstraint("pipeline_run_id", "stage_index", name="uq_pipeline_stage_order"),
    )


class PipelineManifestRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_manifests"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_manifest_id: Mapped[str | None] = mapped_column(String(64))
    manifest_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pipeline_run_id"], ["pipeline_runs.workspace_id", "pipeline_runs.project_id", "pipeline_runs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "stage_run_id"], ["pipeline_stage_runs.workspace_id", "pipeline_stage_runs.project_id", "pipeline_stage_runs.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pipeline_manifest_scope_id"),
        UniqueConstraint("pipeline_run_id", "stage_run_id", name="uq_pipeline_manifest_stage"),
        CheckConstraint("manifest_checksum ~ '^[a-f0-9]{64}$'", name="ck_pipeline_manifest_checksum"),
    )


class PipelineOutputRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "pipeline_outputs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pipeline_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_id: Mapped[str] = mapped_column(String(64), nullable=False)
    asset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    output_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "pipeline_run_id"], ["pipeline_runs.workspace_id", "pipeline_runs.project_id", "pipeline_runs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "stage_run_id"], ["pipeline_stage_runs.workspace_id", "pipeline_stage_runs.project_id", "pipeline_stage_runs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "manifest_id"], ["pipeline_manifests.workspace_id", "pipeline_manifests.project_id", "pipeline_manifests.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_pipeline_output_scope_id"),
        UniqueConstraint("pipeline_run_id", "stage_run_id", "checksum", name="uq_pipeline_output_lineage_checksum"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_pipeline_output_checksum"),
    )


# ---------------------------------------------------------------------------
# External Handoff / Case Bundle / Retrieval persistence
# ---------------------------------------------------------------------------


class ExternalHandoff(Base, CreatedMixin, ScopeMixin):
    """Durable, secret-free lifecycle row for a structured external handoff.

    The command and bundle are retained as canonical JSON projections only;
    credentials, cookies, provider URLs, conversation transcripts and raw
    filesystem paths are deliberately not represented by this schema.  Scope
    is part of every identity/reference constraint so equal opaque IDs in two
    tenants can never be joined accidentally.
    """

    __tablename__ = "external_handoffs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    preview_id: Mapped[str | None] = mapped_column(String(64))
    command_id: Mapped[str] = mapped_column(String(64), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    provider_kind: Mapped[str] = mapped_column(String(40), nullable=False, default="external")
    external_session_id: Mapped[str | None] = mapped_column(String(160))
    action: Mapped[str] = mapped_column(String(16), nullable=False, default="preview")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="previewed")
    command_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    source_checksums_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    bundle_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    receipt_id: Mapped[str | None] = mapped_column(String(64))
    imported_asset_id: Mapped[str | None] = mapped_column(String(64))
    parent_receipt_id: Mapped[str | None] = mapped_column(String(64))
    reason: Mapped[str | None] = mapped_column(String(500))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "command_id"],
            ["structured_commands.workspace_id", "structured_commands.project_id", "structured_commands.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "imported_asset_id"],
            ["assets.workspace_id", "assets.project_id", "assets.id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_external_handoff_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "preview_id", name="uq_external_handoff_preview_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_external_handoff_idempotency"),
        CheckConstraint("action IN ('preview','confirm','reject','rollback','return')", name="ck_external_handoff_action"),
        CheckConstraint("status IN ('previewed','confirmed','rejected','return_pending','returned','rolled_back')", name="ck_external_handoff_status"),
        CheckConstraint("command_digest ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_command_digest"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_request_digest"),
        CheckConstraint("jsonb_typeof(source_checksums_json) = 'array' AND jsonb_array_length(source_checksums_json) BETWEEN 1 AND 64", name="ck_external_handoff_source_checksums"),
        Index("ix_external_handoff_scope_created", "workspace_id", "project_id", "created_at"),
    )

    @property
    def handoff_id(self) -> str:
        return self.id

    @handoff_id.setter
    def handoff_id(self, value: str) -> None:
        self.id = value


class ExternalHandoffReceipt(Base, CreatedMixin, ScopeMixin):
    """Immutable confirm/reject/rollback receipt for an external handoff."""

    __tablename__ = "external_handoff_receipts"

    receipt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    handoff_id: Mapped[str] = mapped_column(String(64), nullable=False)
    command_id: Mapped[str] = mapped_column(String(64), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    command_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    source_checksums_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    reason: Mapped[str | None] = mapped_column(String(500))
    imported_asset_id: Mapped[str | None] = mapped_column(String(64))
    parent_receipt_id: Mapped[str | None] = mapped_column(String(64))
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "handoff_id"],
            ["external_handoffs.workspace_id", "external_handoffs.project_id", "external_handoffs.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "command_id"],
            ["structured_commands.workspace_id", "structured_commands.project_id", "structured_commands.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "imported_asset_id"],
            ["assets.workspace_id", "assets.project_id", "assets.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "parent_receipt_id"],
            ["external_handoff_receipts.workspace_id", "external_handoff_receipts.project_id", "external_handoff_receipts.receipt_id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "receipt_id", name="uq_external_handoff_receipt_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "action", "idempotency_key", name="uq_external_handoff_receipt_idempotency"),
        CheckConstraint("action IN ('confirm','reject','rollback')", name="ck_external_handoff_receipt_action"),
        CheckConstraint("status IN ('confirmed','rejected','rolled_back')", name="ck_external_handoff_receipt_status"),
        CheckConstraint("command_digest ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_receipt_command_digest"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_receipt_request_digest"),
        CheckConstraint("jsonb_typeof(source_checksums_json) = 'array' AND jsonb_array_length(source_checksums_json) BETWEEN 0 AND 64", name="ck_external_handoff_receipt_source_checksums"),
        Index("ix_external_handoff_receipts_target", "workspace_id", "project_id", "handoff_id", "created_at"),
    )


class ExternalHandoffImportRecord(Base, CreatedMixin, ScopeMixin):
    """Returned Asset lineage; rollback only transitions this row."""

    __tablename__ = "external_handoff_imports"

    import_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    receipt_id: Mapped[str] = mapped_column(String(64), nullable=False)
    command_id: Mapped[str] = mapped_column(String(64), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    asset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(100), nullable=False)
    byte_size: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="imported")
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    rolled_back_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "receipt_id"],
            ["external_handoff_receipts.workspace_id", "external_handoff_receipts.project_id", "external_handoff_receipts.receipt_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "command_id"],
            ["structured_commands.workspace_id", "structured_commands.project_id", "structured_commands.id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "asset_id"],
            ["assets.workspace_id", "assets.project_id", "assets.id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "import_id", name="uq_external_handoff_import_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "receipt_id", "idempotency_key", name="uq_external_handoff_import_idempotency"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_import_checksum"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_external_handoff_import_request_digest"),
        CheckConstraint("byte_size > 0", name="ck_external_handoff_import_byte_size"),
        CheckConstraint("status IN ('imported','rolled_back')", name="ck_external_handoff_import_status"),
    )


class CaseBundle(Base, CreatedMixin, ScopeMixin):
    """Immutable canonical Case Bundle envelope (metadata-first)."""

    __tablename__ = "case_bundles"

    bundle_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1.0")
    compatibility: Mapped[str] = mapped_column(String(128), nullable=False, default="generation-studio/case-bundle/1")
    policy: Mapped[str] = mapped_column(String(20), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    canonical_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    # Stable request identity used for replay.  ``canonical_digest`` includes
    # server-generated bundle_id/created_at for the immutable export envelope,
    # so it cannot serve as the same-key idempotency digest across retries.
    # Nullable keeps pre-0044 rows readable; the adapter seals legacy rows on
    # their first replay after reconstructing this projection.
    request_digest: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entries_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "bundle_id", name="uq_case_bundle_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "bundle_id", "principal_id", name="uq_case_bundle_scope_principal"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_case_bundle_idempotency"),
        CheckConstraint("schema_version = '1.0'", name="ck_case_bundle_schema_version"),
        CheckConstraint("compatibility = 'generation-studio/case-bundle/1'", name="ck_case_bundle_compatibility"),
        CheckConstraint("policy IN ('metadata_only','cas_bytes')", name="ck_case_bundle_policy"),
        CheckConstraint("canonical_digest ~ '^[a-f0-9]{64}$'", name="ck_case_bundle_digest"),
        CheckConstraint("request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'", name="ck_case_bundle_request_digest"),
        CheckConstraint("jsonb_typeof(entries_json) = 'array' AND jsonb_array_length(entries_json) BETWEEN 1 AND 64", name="ck_case_bundle_entries"),
        Index("ix_case_bundle_scope_created", "workspace_id", "project_id", "created_at"),
    )

class CaseBundleEntry(Base, CreatedMixin, ScopeMixin):
    """Typed, checksum-pinned entry belonging to a Case Bundle."""

    __tablename__ = "case_bundle_entries"

    entry_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    bundle_id: Mapped[str] = mapped_column(String(64), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_ref_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    role: Mapped[str | None] = mapped_column(String(80))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    byte_size: Mapped[int | None] = mapped_column(BigInteger)
    content_base64: Mapped[str | None] = mapped_column(Text)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "bundle_id"],
            ["case_bundles.workspace_id", "case_bundles.project_id", "case_bundles.bundle_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "bundle_id", "principal_id"],
            ["case_bundles.workspace_id", "case_bundles.project_id", "case_bundles.bundle_id", "case_bundles.principal_id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("workspace_id", "project_id", "entry_id", name="uq_case_bundle_entry_scope_id"),
        UniqueConstraint("bundle_id", "source_type", "source_ref_version_id", name="uq_case_bundle_entry_ref"),
        CheckConstraint("source_type IN ('asset','output_version','identity_version','pattern_version')", name="ck_case_bundle_entry_source_type"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_case_bundle_entry_checksum"),
        CheckConstraint("byte_size IS NULL OR byte_size BETWEEN 0 AND 2147483648", name="ck_case_bundle_entry_byte_size"),
    )


class CaseImportPreview(Base, CreatedMixin, ScopeMixin):
    """Restart-safe, read-only import preview and operation digest."""

    __tablename__ = "case_import_previews"

    preview_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    bundle_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    target_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    bundle_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    operation_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    remap_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    entries_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["source_workspace_id", "source_project_id", "bundle_id"],
            ["case_bundles.workspace_id", "case_bundles.project_id", "case_bundles.bundle_id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "preview_id", name="uq_case_import_preview_scope_id"),
        UniqueConstraint("target_principal_id", "workspace_id", "project_id", "bundle_id", "idempotency_key", name="uq_case_import_preview_idempotency"),
        CheckConstraint("bundle_digest ~ '^[a-f0-9]{64}$'", name="ck_case_import_preview_bundle_digest"),
        CheckConstraint("operation_digest ~ '^[a-f0-9]{64}$'", name="ck_case_import_preview_operation_digest"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_case_import_preview_request_digest"),
        CheckConstraint("jsonb_typeof(entries_json) = 'array' AND jsonb_array_length(entries_json) BETWEEN 1 AND 64", name="ck_case_import_preview_entries"),
    )

class CaseReceipt(Base, CreatedMixin, ScopeMixin):
    """Immutable confirm/rollback receipt for a Case Bundle import."""

    __tablename__ = "case_receipts"

    receipt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    bundle_id: Mapped[str] = mapped_column(String(64), nullable=False)
    bundle_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    operation_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    imported_record_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    parent_receipt_id: Mapped[str | None] = mapped_column(String(64))
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "bundle_id"],
            ["case_bundles.workspace_id", "case_bundles.project_id", "case_bundles.bundle_id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "parent_receipt_id"],
            ["case_receipts.workspace_id", "case_receipts.project_id", "case_receipts.receipt_id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "receipt_id", name="uq_case_receipt_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "action", "idempotency_key", name="uq_case_receipt_idempotency"),
        CheckConstraint("action IN ('confirm','rollback')", name="ck_case_receipt_action"),
        CheckConstraint("status IN ('confirmed','rolled_back')", name="ck_case_receipt_status"),
        CheckConstraint("bundle_digest ~ '^[a-f0-9]{64}$'", name="ck_case_receipt_bundle_digest"),
        CheckConstraint("operation_digest ~ '^[a-f0-9]{64}$'", name="ck_case_receipt_operation_digest"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_case_receipt_request_digest"),
        CheckConstraint("jsonb_typeof(imported_record_ids_json) = 'array' AND jsonb_array_length(imported_record_ids_json) BETWEEN 1 AND 64", name="ck_case_receipt_import_ids"),
    )

class CaseImportRecord(Base, CreatedMixin, ScopeMixin):
    """Imported Asset lineage; rollback transitions status, never deletes source."""

    __tablename__ = "case_import_records"

    import_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    receipt_id: Mapped[str] = mapped_column(String(64), nullable=False)
    bundle_id: Mapped[str] = mapped_column(String(64), nullable=False)
    source_entry_id: Mapped[str] = mapped_column(String(64), nullable=False)
    asset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    byte_size: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="imported")
    rolled_back_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "receipt_id"],
            ["case_receipts.workspace_id", "case_receipts.project_id", "case_receipts.receipt_id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "bundle_id"],
            ["case_bundles.workspace_id", "case_bundles.project_id", "case_bundles.bundle_id"],
            ondelete="RESTRICT",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "asset_id"],
            ["assets.workspace_id", "assets.project_id", "assets.id"],
            ondelete="RESTRICT",
        ),
        UniqueConstraint("workspace_id", "project_id", "import_id", name="uq_case_import_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "receipt_id", "source_entry_id", name="uq_case_import_entry"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_case_import_checksum"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_case_import_request_digest"),
        CheckConstraint("byte_size IS NULL OR byte_size BETWEEN 0 AND 2147483648", name="ck_case_import_byte_size"),
        CheckConstraint("status IN ('imported','rolled_back')", name="ck_case_import_status"),
    )

class RetrievalCase(Base, CreatedMixin, ScopeMixin):
    """Materialized, lexical-safe retrieval projection row."""

    __tablename__ = "retrieval_cases"

    case_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    evaluation_id: Mapped[str | None] = mapped_column(String(64))
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    output_id: Mapped[str | None] = mapped_column(String(64))
    asset_id: Mapped[str | None] = mapped_column(String(64))
    run_id: Mapped[str | None] = mapped_column(String(64))
    manifest_id: Mapped[str | None] = mapped_column(String(64))
    decision: Mapped[str | None] = mapped_column(String(32))
    score: Mapped[float | None] = mapped_column(Float)
    reason: Mapped[str | None] = mapped_column(String(500))
    dimensions_json: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False, default=dict)
    tags_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    workflow_key: Mapped[str | None] = mapped_column(String(160))
    workflow_version: Mapped[str | None] = mapped_column(String(160))
    model_checksums_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    seed: Mapped[int | None] = mapped_column(BigInteger)
    stage: Mapped[str | None] = mapped_column(String(80))
    pattern_id: Mapped[str | None] = mapped_column(String(64))
    identity_id: Mapped[str | None] = mapped_column(String(64))
    parameters_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False)
    stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    deleted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    projection_version: Mapped[str] = mapped_column(String(32), nullable=False, default="retrieval.v1")
    projection_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "case_id", name="uq_retrieval_case_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "evaluation_id", name="uq_retrieval_case_evaluation"),
        CheckConstraint("status IN ('succeeded','failed','cancelled','quarantined')", name="ck_retrieval_case_status"),
        CheckConstraint("score IS NULL OR score BETWEEN 0 AND 1", name="ck_retrieval_case_score"),
        CheckConstraint("projection_hash ~ '^[a-f0-9]{64}$'", name="ck_retrieval_case_projection_hash"),
        Index("ix_retrieval_case_search", "workspace_id", "project_id", "created_at", "case_id"),
        Index("ix_retrieval_case_decision", "workspace_id", "project_id", "decision", "created_at"),
    )

class RetrievalRebuildReceipt(Base, CreatedMixin, ScopeMixin):
    """Durable rebuild receipt binding projection hash/read point."""

    __tablename__ = "retrieval_rebuild_receipts"

    receipt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    projection_version: Mapped[str] = mapped_column(String(32), nullable=False)
    projection_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    # Digest of the complete case + analytics materialization.  It is kept
    # separate from ``projection_hash`` (which covers cases only) so a
    # historical receipt cannot be replayed with a different rollup set.
    materialization_digest: Mapped[str | None] = mapped_column(String(64), nullable=True)
    record_count: Mapped[int] = mapped_column(BigInteger, nullable=False)
    ignored_stale_or_deleted: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "receipt_id", name="uq_retrieval_rebuild_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_retrieval_rebuild_idempotency"),
        CheckConstraint("projection_hash ~ '^[a-f0-9]{64}$'", name="ck_retrieval_rebuild_hash"),
        CheckConstraint(
            "materialization_digest IS NULL OR materialization_digest ~ '^[a-f0-9]{64}$'",
            name="ck_retrieval_materialization_digest",
        ),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_retrieval_rebuild_request_digest"),
        CheckConstraint("record_count >= 0 AND ignored_stale_or_deleted >= 0", name="ck_retrieval_rebuild_counts"),
    )


class RetrievalProjectionHead(Base, CreatedMixin, ScopeMixin):
    """Project-scoped mutable head for the active retrieval generation.

    Retrieval rows are replaced as one materialized-view generation.  A
    separate head is required because an empty projection has no row hash/count
    evidence that can identify which historical receipt is active.
    """

    __tablename__ = "retrieval_projection_heads"

    active_receipt_id: Mapped[str | None] = mapped_column(String(64))
    projection_hash: Mapped[str | None] = mapped_column(String(64))
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    __table_args__ = (
        PrimaryKeyConstraint("workspace_id", "project_id", name="pk_retrieval_projection_head"),
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "projection_hash IS NULL OR projection_hash ~ '^[a-f0-9]{64}$'",
            name="ck_retrieval_head_hash",
        ),
        CheckConstraint("generation >= 0", name="ck_retrieval_head_generation"),
    )

class AnalyticsRollup(Base, CreatedMixin, ScopeMixin):
    """Versioned analytics metric row for a pinned retrieval query/read point."""

    __tablename__ = "analytics_rollups"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str | None] = mapped_column(String(64))
    definition_version: Mapped[str] = mapped_column(String(32), nullable=False, default="analytics.v1")
    accepted_denominator_definition: Mapped[str] = mapped_column(String(500), nullable=False)
    query_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    group_by: Mapped[str] = mapped_column(String(24), nullable=False)
    key: Mapped[str] = mapped_column(String(200), nullable=False)
    case_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    success_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    failure_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    cancelled_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    quarantined_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    accepted_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    accepted_denominator: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    acceptance_rate: Mapped[float | None] = mapped_column(Float)
    average_score: Mapped[float | None] = mapped_column(Float)
    decision_counts_json: Mapped[dict[str, int]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "query_digest", "as_of", "group_by", "key", name="uq_analytics_rollup_query_group"),
        CheckConstraint("definition_version = 'analytics.v1'", name="ck_analytics_rollup_definition"),
        CheckConstraint("query_digest ~ '^[a-f0-9]{64}$'", name="ck_analytics_rollup_query_digest"),
        CheckConstraint("group_by IN ('overall','workflow','model','tag','dimension','parameter','stage','decision')", name="ck_analytics_rollup_group"),
        CheckConstraint("case_count >= 0 AND success_count >= 0 AND failure_count >= 0 AND cancelled_count >= 0 AND quarantined_count >= 0 AND accepted_count >= 0 AND accepted_denominator >= 0", name="ck_analytics_rollup_counts"),
        CheckConstraint("acceptance_rate IS NULL OR acceptance_rate BETWEEN 0 AND 1", name="ck_analytics_rollup_acceptance_rate"),
        CheckConstraint("average_score IS NULL OR average_score BETWEEN 0 AND 1", name="ck_analytics_rollup_average_score"),
        Index("ix_analytics_rollup_scope_asof", "workspace_id", "project_id", "as_of"),
    )

    @property
    def rollup_id(self) -> str:
        return self.id

    @rollup_id.setter
    def rollup_id(self, value: str) -> None:
        self.id = value


# Standalone non-H3 Video Studio -------------------------------------------
# These rows are deliberately separate from H3.  They retain typed semantic
# selections, preview/apply confirmation, and output lineage while the shared
# ``runs``/``assets``/``execution_manifests`` tables remain the execution and
# CAS source of truth.
class VideoCapabilityRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_capabilities"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(80), nullable=False)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification: Mapped[str] = mapped_column(String(16), nullable=False, default="unverified")
    workflow_selector_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    workflow_version_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    render_profile_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    generation_model_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    adapter_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    pipeline_preset_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    supported_binding_roles_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_capability_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "name", name="uq_video_capability_scope_name"),
    )


class VideoProfileRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_profiles"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="video_prompt")
    workflow_selector_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    generation_model_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    adapter_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    pipeline_preset_ids_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    supported_binding_roles_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    supported_codecs_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    supports_audio: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    supports_poster: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    verification: Mapped[str] = mapped_column(String(16), nullable=False, default="unverified")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_profile_scope_id"),
    )


class VideoPlanRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_plans"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="video_prompt")
    mode: Mapped[str] = mapped_column(String(16), nullable=False)
    natural_request: Mapped[str | None] = mapped_column(Text)
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    provider_id: Mapped[str | None] = mapped_column(String(64))
    model_id: Mapped[str | None] = mapped_column(String(96))
    version_refs_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    workflow_selector_id: Mapped[str] = mapped_column(String(64), nullable=False)
    workflow_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    render_profile_id: Mapped[str] = mapped_column(String(64), nullable=False)
    generation_model_id: Mapped[str] = mapped_column(String(96), nullable=False)
    adapter_id: Mapped[str | None] = mapped_column(String(96))
    workflow_selection_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    media_settings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    plan_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    # Prompt Assistant lineage for natural plans.  The public VideoPlan keeps
    # the canonical version_refs only; these scoped columns preserve the
    # durable typed revision/raw output provenance for restart and audit.
    prompt_job_id: Mapped[str | None] = mapped_column(String(64))
    prompt_draft_id: Mapped[str | None] = mapped_column(String(64))
    prompt_revision_id: Mapped[str | None] = mapped_column(String(64))
    prompt_input_checksum: Mapped[str | None] = mapped_column(String(64))
    prompt_output_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    prompt_provenance_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="draft")
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    # Digest of the caller's typed request before provider-generated prompt
    # text is attached.  It lets a restarted production API replay a durable
    # natural plan without contacting an unavailable provider first.
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_plan_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_video_plan_idempotency"),
        CheckConstraint("purpose = 'video_prompt'", name="ck_video_plan_purpose"),
        CheckConstraint("mode IN ('natural','manual')", name="ck_video_plan_mode"),
        CheckConstraint("status IN ('draft','previewed','validated','applied','queued','failed')", name="ck_video_plan_status"),
        CheckConstraint("plan_checksum ~ '^[a-f0-9]{64}$'", name="ck_video_plan_checksum"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_video_plan_request_digest"),
    )


class VideoPreviewRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_previews"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="video_prompt")
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    workflow_selection_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    media_settings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    plan_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    preview_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    validation_state: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    validation_errors_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    rendered_preview: Mapped[str] = mapped_column(Text, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["video_plans.workspace_id", "video_plans.project_id", "video_plans.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_preview_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "plan_id", "idempotency_key", name="uq_video_preview_idempotency"),
        CheckConstraint("validation_state IN ('pending','valid','invalid')", name="ck_video_preview_validation_state"),
    )


class VideoApplicationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_applications"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    preview_id: Mapped[str | None] = mapped_column(String(64))
    job_id: Mapped[str | None] = mapped_column(String(64))
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="video_prompt")
    prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    workflow_selection_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    asset_bindings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    media_settings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="awaiting_confirmation")
    proposal_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    semantic_diff_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64))
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["video_plans.workspace_id", "video_plans.project_id", "video_plans.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "preview_id"], ["video_previews.workspace_id", "video_previews.project_id", "video_previews.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_application_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_video_application_idempotency"),
        CheckConstraint("status IN ('awaiting_confirmation','confirmed','rejected')", name="ck_video_application_status"),
    )


class VideoJobRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_jobs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    plan_id: Mapped[str] = mapped_column(String(64), nullable=False)
    application_id: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id", ondelete="CASCADE"), nullable=False)
    purpose: Mapped[str] = mapped_column(String(32), nullable=False, default="video_prompt")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    fencing_token: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_owner: Mapped[str | None] = mapped_column(String(160))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    output_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    error_code: Mapped[str | None] = mapped_column(String(80))
    retry_of_job_id: Mapped[str | None] = mapped_column(String(64))
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "plan_id"], ["video_plans.workspace_id", "video_plans.project_id", "video_plans.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "application_id"], ["video_applications.workspace_id", "video_applications.project_id", "video_applications.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_job_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_video_job_idempotency"),
        CheckConstraint("purpose = 'video_prompt'", name="ck_video_job_purpose"),
        CheckConstraint("status IN ('draft','queued','claimed','running','output_pending','succeeded','failed','cancel_requested','cancelled','quarantined')", name="ck_video_job_status"),
        CheckConstraint("progress >= 0 AND progress <= 1", name="ck_video_job_progress"),
        CheckConstraint("attempt >= 1", name="ck_video_job_attempt"),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_video_job_request_digest"),
        Index("ix_video_job_scope_created", "workspace_id", "project_id", "created_at", "id"),
    )


class VideoOutputRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "video_outputs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    asset_id: Mapped[str] = mapped_column(ForeignKey("assets.id", ondelete="RESTRICT"), nullable=False)
    output_version_id: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    manifest_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(127), nullable=False)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    fps: Mapped[float] = mapped_column(Float, nullable=False)
    codec: Mapped[str] = mapped_column(String(32), nullable=False)
    audio_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    poster_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    lineage_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    content_url: Mapped[str] = mapped_column(String(512), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "job_id"], ["video_jobs.workspace_id", "video_jobs.project_id", "video_jobs.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "asset_id"], ["assets.workspace_id", "assets.project_id", "assets.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_video_output_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "checksum", name="uq_video_output_scope_checksum"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_video_output_checksum"),
    )


class WorkerHeartbeatRecord(Base, CreatedMixin):
    """Cross-process liveness marker consumed by the API health projection.

    Heartbeats are intentionally keyed by the server-issued worker ID rather
    than by a process-local cache.  ``observed_at`` is updated atomically by
    the worker store and the API reads the newest row across all workers.
    No token, host path, or provider payload is persisted here.
    """

    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    __table_args__ = (
        CheckConstraint("worker_id ~ '^wrk_[A-Za-z0-9_-]{8,60}$'", name="ck_worker_heartbeat_id"),
        CheckConstraint("generation >= 0", name="ck_worker_heartbeat_generation"),
        Index("ix_worker_heartbeats_observed_at", "observed_at"),
    )


# PostgreSQL-backed Variation Generator.  Candidate rows are stable identities;
# prompt and sampling values live in append-only revision rows.  Every foreign
# key that crosses a tenant boundary includes workspace/project, so an opaque
# id alone can never join rows from another project.
class VariationCandidateRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_candidates"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    axis: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", server_default="active")
    latest_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        # The revision table points back to the stable candidate.  ``use_alter``
        # allows metadata-driven creation of the two-table cycle; migration
        # 0022 adds this pointer after both tables exist.
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "latest_revision_id"],
            [
                "variation_candidate_revisions.workspace_id",
                "variation_candidate_revisions.project_id",
                "variation_candidate_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_candidate_latest_revision_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_candidate_scope_id"),
        CheckConstraint(
            "axis IN ('outfit','pose','expression','background','camera','lighting')",
            name="ck_variation_candidate_axis",
        ),
        CheckConstraint("status IN ('active','archived')", name="ck_variation_candidate_status"),
        Index(
            "ix_variation_candidates_scope_axis_status_created",
            "workspace_id",
            "project_id",
            "axis",
            "status",
            "created_at",
        ),
    )


class VariationCandidateRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_candidate_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    positive_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    negative_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    tags_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    requires_tags_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    excludes_tags_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    base_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "candidate_id"],
            ["variation_candidates.workspace_id", "variation_candidates.project_id", "variation_candidates.id"],
            ondelete="CASCADE",
            name="fk_variation_candidate_revision_candidate_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_candidate_revision_scope_id"),
        UniqueConstraint(
            "workspace_id",
            "project_id",
            "candidate_id",
            "revision",
            name="uq_variation_candidate_revision_number",
        ),
        CheckConstraint("revision >= 1", name="ck_variation_candidate_revision_number"),
        CheckConstraint("length(trim(label)) > 0", name="ck_variation_candidate_revision_label"),
        CheckConstraint("base_weight > 0 AND base_weight <= 1000000", name="ck_variation_candidate_revision_weight"),
        CheckConstraint("quality_score >= 0 AND quality_score <= 1", name="ck_variation_candidate_revision_quality"),
        CheckConstraint("immutable = TRUE", name="ck_variation_candidate_revision_immutable"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_candidate_revision_checksum"),
        Index(
            "ix_variation_candidate_revisions_scope_candidate_revision",
            "workspace_id",
            "project_id",
            "candidate_id",
            "revision",
        ),
    )


class VariationPreviewRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_previews"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    parent_preview_id: Mapped[str | None] = mapped_column(String(64))
    source_combination_id: Mapped[str | None] = mapped_column(String(64))
    request_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    canonical_image_request_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    master_seed: Mapped[int] = mapped_column(BigInteger, nullable=False)
    requested_count: Mapped[int] = mapped_column(Integer, nullable=False)
    scoring_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1.0", server_default="1.0")
    scoring_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(8), nullable=False, default="1.0", server_default="1.0")
    prompt_program_revision_id: Mapped[str | None] = mapped_column(String(64))
    prompt_schema_revision_id: Mapped[str | None] = mapped_column(String(64))
    compiler_version: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "parent_preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="RESTRICT",
            name="fk_variation_preview_parent_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "source_combination_id"],
            ["variation_combinations.workspace_id", "variation_combinations.project_id", "variation_combinations.id"],
            ondelete="RESTRICT",
            name="fk_variation_preview_source_combination_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_preview_scope_id"),
        UniqueConstraint(
            "principal_id",
            "workspace_id",
            "project_id",
            "idempotency_key",
            name="uq_variation_preview_idempotency",
        ),
        CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_variation_preview_digest"),
        CheckConstraint("master_seed >= 0 AND master_seed <= 9223372036854775807", name="ck_variation_preview_seed"),
        CheckConstraint("requested_count >= 1 AND requested_count <= 64", name="ck_variation_preview_count"),
        CheckConstraint("scoring_version = '1.0'", name="ck_variation_preview_scoring_version"),
        CheckConstraint("schema_version IN ('1.0','2.0')", name="ck_variation_preview_schema_version_v2"),
        CheckConstraint(
            "(schema_version = '1.0' AND prompt_program_revision_id IS NULL "
            "AND prompt_schema_revision_id IS NULL AND compiler_version IS NULL) OR "
            "(schema_version = '2.0' AND prompt_program_revision_id IS NOT NULL "
            "AND prompt_schema_revision_id IS NOT NULL AND compiler_version IS NOT NULL)",
            name="ck_variation_preview_schema_pin_v2",
        ),
        Index(
            "ix_variation_previews_principal_scope_created",
            "principal_id",
            "workspace_id",
            "project_id",
            "created_at",
        ),
    )


class VariationPreviewCandidateRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_preview_candidates"

    preview_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    candidate_revision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    axis: Mapped[str] = mapped_column(String(24), nullable=False)
    candidate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    candidate_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    base_effective_weight: Mapped[float] = mapped_column(Float, nullable=False)
    stats_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="CASCADE",
            name="fk_variation_preview_candidate_preview_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "candidate_revision_id"],
            [
                "variation_candidate_revisions.workspace_id",
                "variation_candidate_revisions.project_id",
                "variation_candidate_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_preview_candidate_revision_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "candidate_id"],
            ["variation_candidates.workspace_id", "variation_candidates.project_id", "variation_candidates.id"],
            ondelete="RESTRICT",
            name="fk_variation_preview_candidate_candidate_scope",
        ),
        UniqueConstraint("preview_id", "axis", "candidate_id", name="uq_variation_preview_candidate_axis_candidate"),
        CheckConstraint(
            "axis IN ('outfit','pose','expression','background','camera','lighting')",
            name="ck_variation_preview_candidate_axis",
        ),
        CheckConstraint("base_effective_weight > 0 AND base_effective_weight <= 1000000000", name="ck_variation_preview_candidate_weight"),
        CheckConstraint("candidate_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_preview_candidate_checksum"),
        Index(
            "ix_variation_preview_candidates_scope_candidate_created",
            "workspace_id",
            "project_id",
            "candidate_id",
            "created_at",
        ),
    )


class VariationCombinationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_combinations"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    preview_id: Mapped[str] = mapped_column(String(64), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    positive_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    negative_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    sample_seed: Mapped[int] = mapped_column(BigInteger, nullable=False)
    combination_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    score_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    party_size: Mapped[int | None] = mapped_column(SmallInteger)
    pose_frame_index: Mapped[int | None] = mapped_column(SmallInteger)
    compiled_plan_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    compiled_plan_checksum: Mapped[str | None] = mapped_column(String(64))
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="CASCADE",
            name="fk_variation_combination_preview_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_combination_scope_id"),
        UniqueConstraint("preview_id", "ordinal", name="uq_variation_combination_ordinal"),
        UniqueConstraint("preview_id", "combination_checksum", name="uq_variation_combination_checksum"),
        CheckConstraint("ordinal >= 0", name="ck_variation_combination_ordinal"),
        CheckConstraint("sample_seed >= 0 AND sample_seed <= 9223372036854775807", name="ck_variation_combination_seed"),
        CheckConstraint("combination_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_combination_checksum"),
        CheckConstraint(
            "(party_size IS NULL AND compiled_plan_json IS NULL AND compiled_plan_checksum IS NULL) OR "
            "(party_size BETWEEN 1 AND 8 AND jsonb_typeof(compiled_plan_json) = 'object' "
            "AND compiled_plan_checksum ~ '^[a-f0-9]{64}$')",
            name="ck_variation_combination_v2_plan",
        ),
        CheckConstraint(
            "pose_frame_index IS NULL OR pose_frame_index >= 0",
            name="ck_variation_combination_v2_pose_frame",
        ),
        Index("ix_variation_combinations_preview_ordinal", "preview_id", "ordinal"),
    )


class VariationCombinationMemberRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_combination_members"

    combination_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    axis: Mapped[str] = mapped_column(String(24), primary_key=True)
    candidate_id: Mapped[str] = mapped_column(String(64), nullable=False)
    candidate_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    candidate_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    label_snapshot: Mapped[str] = mapped_column(String(160), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "combination_id"],
            ["variation_combinations.workspace_id", "variation_combinations.project_id", "variation_combinations.id"],
            ondelete="CASCADE",
            name="fk_variation_combination_member_combination_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "candidate_revision_id"],
            [
                "variation_candidate_revisions.workspace_id",
                "variation_candidate_revisions.project_id",
                "variation_candidate_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_combination_member_revision_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "candidate_id"],
            ["variation_candidates.workspace_id", "variation_candidates.project_id", "variation_candidates.id"],
            ondelete="RESTRICT",
            name="fk_variation_combination_member_candidate_scope",
        ),
        CheckConstraint(
            "axis IN ('outfit','pose','expression','background','camera','lighting')",
            name="ck_variation_combination_member_axis",
        ),
        CheckConstraint("candidate_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_combination_member_checksum"),
        Index(
            "ix_variation_combination_members_scope_candidate_created",
            "workspace_id",
            "project_id",
            "candidate_id",
            "created_at",
        ),
    )


class VariationRunBindingRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_run_bindings"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="CASCADE"), nullable=False)
    preview_id: Mapped[str] = mapped_column(String(64), nullable=False)
    combination_id: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    operation_idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    derived_run_idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="CASCADE",
            name="fk_variation_binding_preview_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "combination_id"],
            ["variation_combinations.workspace_id", "variation_combinations.project_id", "variation_combinations.id"],
            ondelete="RESTRICT",
            name="fk_variation_binding_combination_scope",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "run_id"],
            ["runs.workspace_id", "runs.project_id", "runs.id"],
            ondelete="RESTRICT",
            name="fk_variation_binding_run_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_binding_scope_id"),
        UniqueConstraint(
            "principal_id",
            "workspace_id",
            "project_id",
            "operation_idempotency_key",
            "combination_id",
            name="uq_variation_binding_operation_combination",
        ),
        UniqueConstraint("workspace_id", "project_id", "run_id", name="uq_variation_binding_run_scope"),
        Index(
            "ix_variation_bindings_principal_scope_created",
            "principal_id",
            "workspace_id",
            "project_id",
            "created_at",
        ),
        Index("ix_variation_bindings_scope_combination", "workspace_id", "project_id", "combination_id"),
    )


# Generic Prompt Program V2 persistence.  Stable rows own namespace identity;
# every editable payload is an append-only immutable revision.  Role IDs and
# definition JSON remain data-driven so adding a component does not require a
# migration or a Python enum update.
# Generic Generation Preset persistence.  Stable rows own the opaque preset
# identity while every user-editable payload is retained as an immutable
# revision.  The latest pointer is a deferred scoped foreign key so creating a
# preset and its first revision remains one transaction without a nullable
# bootstrap window.  ``status=deleted`` is used for tombstones; revisions are
# intentionally retained for provenance/recovery instead of being cascaded.
class PresetRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "presets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    latest_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", server_default="active")
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "latest_revision_id"],
            ["preset_revisions.workspace_id", "preset_revisions.project_id", "preset_revisions.id"],
            ondelete="RESTRICT",
            name="fk_preset_latest_revision_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_preset_scope_id"),
        CheckConstraint("status IN ('active','deleted')", name="ck_preset_status"),
        Index("ix_presets_scope_owner_status_created", "workspace_id", "project_id", "owner_principal_id", "status", "created_at"),
        Index("ix_presets_scope_updated", "workspace_id", "project_id", "updated_at"),
    )

    @property
    def preset_id(self) -> str:
        """Public/domain spelling for the SQL ``id`` column."""

        return self.id


class PresetRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "preset_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    preset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    owner_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(String(500), nullable=False, default="", server_default="")
    prompt_json: Mapped[Any] = mapped_column(JSONB, nullable=False, default="", server_default=text("'\"\"'"))
    image_settings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'"))
    generation_settings_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'"))
    attachments_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, server_default=text("'[]'"))
    model_id: Mapped[str | None] = mapped_column(String(160))
    model_family: Mapped[str | None] = mapped_column(String(160))
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default=text("'{}'"))
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preset_id"],
            ["presets.workspace_id", "presets.project_id", "presets.id"],
            ondelete="CASCADE",
            name="fk_preset_revision_preset_scope",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_preset_revision_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "preset_id", "revision", name="uq_preset_revision_number"),
        CheckConstraint("revision >= 1", name="ck_preset_revision_number"),
        CheckConstraint("length(trim(name)) > 0", name="ck_preset_revision_name"),
        CheckConstraint("jsonb_typeof(image_settings_json) = 'object'", name="ck_preset_revision_image_settings"),
        CheckConstraint("jsonb_typeof(generation_settings_json) = 'object'", name="ck_preset_revision_generation_settings"),
        CheckConstraint("jsonb_typeof(attachments_json) = 'array'", name="ck_preset_revision_attachments"),
        CheckConstraint("jsonb_typeof(metadata_json) = 'object'", name="ck_preset_revision_metadata"),
        CheckConstraint("immutable = TRUE", name="ck_preset_revision_immutable"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_preset_revision_checksum"),
        Index("ix_preset_revisions_scope_preset_revision", "workspace_id", "project_id", "preset_id", "revision"),
    )

    @property
    def preset_revision_id(self) -> str:
        """Public/domain spelling for the SQL ``id`` column."""

        return self.id


class VariationPromptComponentRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_components"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    component_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    role_id: Mapped[str | None] = mapped_column(String(64))
    namespace_path: Mapped[str] = mapped_column(String(512), nullable=False)
    material_category: Mapped[str | None] = mapped_column(String(16))
    handle: Mapped[str | None] = mapped_column(String(64))
    aliases_json: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, server_default=text("'[]'"))
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", server_default="active")
    latest_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "latest_revision_id"],
            [
                "variation_prompt_component_revisions.workspace_id",
                "variation_prompt_component_revisions.project_id",
                "variation_prompt_component_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_prompt_component_latest_revision_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_prompt_component_scope_id"),
        UniqueConstraint(
            "workspace_id", "project_id", "namespace_path", name="uq_variation_prompt_component_namespace"
        ),
        CheckConstraint(
            "component_kind IN ('selectable','fragment')", name="ck_variation_prompt_component_kind"
        ),
        CheckConstraint(
            "(component_kind = 'selectable' AND role_id IS NOT NULL) OR "
            "(component_kind = 'fragment' AND role_id IS NULL)",
            name="ck_variation_prompt_component_role",
        ),
        CheckConstraint(
            "namespace_path ~ '^[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)*$' "
            "AND length(namespace_path) <= 512 AND namespace_path NOT LIKE '%//%'",
            name="ck_variation_prompt_component_namespace",
        ),
        CheckConstraint("status IN ('active','archived')", name="ck_variation_prompt_component_status"),
        CheckConstraint(
            "material_category IS NULL OR material_category IN ('character','style','prop','background','outfit')",
            name="ck_variation_prompt_component_material_category",
        ),
        CheckConstraint("jsonb_typeof(aliases_json) = 'array'", name="ck_variation_prompt_component_aliases_array"),
        Index(
            "uq_variation_prompt_component_scope_handle",
            "workspace_id", "project_id", text("lower(handle)"),
            unique=True, postgresql_where=text("handle IS NOT NULL"),
        ),
        Index(
            "ix_variation_prompt_components_scope_role_status_namespace",
            "workspace_id",
            "project_id",
            "role_id",
            "status",
            "namespace_path",
        ),
    )


class VariationPromptComponentRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_component_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    component_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    template_source: Mapped[str] = mapped_column(Text, nullable=False, default="")
    default_category: Mapped[str | None] = mapped_column(String(80))
    positive_segments_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    positive_segments_ast_json: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    negative_template_source: Mapped[str] = mapped_column(Text, nullable=False, default="")
    natural_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_assets_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'")
    )
    provenance_json: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'")
    )
    negative_template_ast_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    parameters_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    exports_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    compatibility_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    base_weight: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_id"],
            [
                "variation_prompt_components.workspace_id",
                "variation_prompt_components.project_id",
                "variation_prompt_components.id",
            ],
            ondelete="CASCADE",
            name="fk_variation_prompt_component_revision_component",
        ),
        UniqueConstraint(
            "workspace_id", "project_id", "id", name="uq_variation_prompt_component_revision_scope_id"
        ),
        UniqueConstraint(
            "workspace_id",
            "project_id",
            "component_id",
            "revision",
            name="uq_variation_prompt_component_revision_number",
        ),
        CheckConstraint("revision >= 1", name="ck_variation_prompt_component_revision_number"),
        CheckConstraint("length(trim(label)) > 0", name="ck_variation_prompt_component_revision_label"),
        CheckConstraint(
            "base_weight > 0 AND base_weight <= 1000000", name="ck_variation_prompt_component_revision_weight"
        ),
        CheckConstraint(
            "quality_score >= 0 AND quality_score <= 1", name="ck_variation_prompt_component_revision_quality"
        ),
        CheckConstraint("immutable = TRUE", name="ck_variation_prompt_component_revision_immutable"),
        CheckConstraint(
            "checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_prompt_component_revision_checksum"
        ),
        Index(
            "ix_variation_prompt_component_revisions_scope_component_revision",
            "workspace_id",
            "project_id",
            "component_id",
            "revision",
        ),
    )


class VariationPromptProgramRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_programs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", server_default="active")
    latest_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "latest_revision_id"],
            [
                "variation_prompt_program_revisions.workspace_id",
                "variation_prompt_program_revisions.project_id",
                "variation_prompt_program_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_prompt_program_latest_revision_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_prompt_program_scope_id"),
        CheckConstraint("length(trim(label)) > 0", name="ck_variation_prompt_program_label"),
        CheckConstraint("status IN ('active','archived')", name="ck_variation_prompt_program_status"),
        Index("ix_variation_prompt_programs_scope_status_created", "workspace_id", "project_id", "status", "created_at"),
    )


class VariationPromptProgramRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_program_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    program_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    definition_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "program_id"],
            [
                "variation_prompt_programs.workspace_id",
                "variation_prompt_programs.project_id",
                "variation_prompt_programs.id",
            ],
            ondelete="CASCADE",
            name="fk_variation_prompt_program_revision_program",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_prompt_program_revision_scope_id"),
        UniqueConstraint(
            "workspace_id", "project_id", "program_id", "revision", name="uq_variation_prompt_program_revision_number"
        ),
        CheckConstraint("revision >= 1", name="ck_variation_prompt_program_revision_number"),
        CheckConstraint("jsonb_typeof(definition_json) = 'object'", name="ck_variation_prompt_program_revision_definition"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_prompt_program_revision_checksum"),
        CheckConstraint("immutable = TRUE", name="ck_variation_prompt_program_revision_immutable"),
        Index(
            "ix_variation_prompt_program_revisions_scope_program_revision",
            "workspace_id",
            "project_id",
            "program_id",
            "revision",
        ),
    )


class VariationPromptSchemaRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_schemas"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active", server_default="active")
    latest_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "latest_revision_id"],
            [
                "variation_prompt_schema_revisions.workspace_id",
                "variation_prompt_schema_revisions.project_id",
                "variation_prompt_schema_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_prompt_schema_latest_revision_scope",
            use_alter=True,
            deferrable=True,
            initially="DEFERRED",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_prompt_schema_scope_id"),
        CheckConstraint("length(trim(label)) > 0", name="ck_variation_prompt_schema_label"),
        CheckConstraint("status IN ('active','archived')", name="ck_variation_prompt_schema_status"),
        Index("ix_variation_prompt_schemas_scope_status_created", "workspace_id", "project_id", "status", "created_at"),
    )


class VariationPromptSchemaRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_prompt_schema_revisions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_id: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    definition_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    immutable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="true")
    created_by_principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "schema_id"],
            [
                "variation_prompt_schemas.workspace_id",
                "variation_prompt_schemas.project_id",
                "variation_prompt_schemas.id",
            ],
            ondelete="CASCADE",
            name="fk_variation_prompt_schema_revision_schema",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_prompt_schema_revision_scope_id"),
        UniqueConstraint(
            "workspace_id", "project_id", "schema_id", "revision", name="uq_variation_prompt_schema_revision_number"
        ),
        CheckConstraint("revision >= 1", name="ck_variation_prompt_schema_revision_number"),
        CheckConstraint("jsonb_typeof(definition_json) = 'object'", name="ck_variation_prompt_schema_revision_definition"),
        CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_prompt_schema_revision_checksum"),
        CheckConstraint("immutable = TRUE", name="ck_variation_prompt_schema_revision_immutable"),
        Index(
            "ix_variation_prompt_schema_revisions_scope_schema_revision",
            "workspace_id",
            "project_id",
            "schema_id",
            "revision",
        ),
    )


class VariationPreviewComponentSnapshotRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_preview_component_snapshots"

    preview_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    stage_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slot_index: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    component_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64), nullable=False)
    scope_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    component_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    component_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    namespace_path: Mapped[str] = mapped_column(String(512), nullable=False)
    base_effective_weight: Mapped[float] = mapped_column(Float, nullable=False)
    score_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="CASCADE",
            name="fk_variation_preview_component_snapshot_preview",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_id"],
            [
                "variation_prompt_components.workspace_id",
                "variation_prompt_components.project_id",
                "variation_prompt_components.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_preview_component_snapshot_component",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_revision_id"],
            [
                "variation_prompt_component_revisions.workspace_id",
                "variation_prompt_component_revisions.project_id",
                "variation_prompt_component_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_preview_component_snapshot_revision",
        ),
        CheckConstraint(
            "(scope_kind = 'scene' AND slot_index = -1) OR (scope_kind = 'slot' AND slot_index BETWEEN 0 AND 7)",
            name="ck_variation_preview_component_snapshot_scope",
        ),
        CheckConstraint(
            "component_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_preview_component_snapshot_checksum"
        ),
        CheckConstraint(
            "base_effective_weight > 0 AND base_effective_weight <= 1000000000",
            name="ck_variation_preview_component_snapshot_weight",
        ),
        UniqueConstraint(
            "preview_id", "stage_id", "slot_index", "component_id", name="uq_variation_preview_component_snapshot_key"
        ),
        Index(
            "ix_variation_preview_component_snapshots_scope_component_created",
            "workspace_id",
            "project_id",
            "component_id",
            "created_at",
        ),
    )


class VariationCombinationComponentMemberRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_combination_component_members"

    combination_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    stage_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    slot_index: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64), nullable=False)
    scope_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    component_id: Mapped[str] = mapped_column(String(64), nullable=False)
    component_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    component_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    namespace_path_snapshot: Mapped[str] = mapped_column(String(512), nullable=False)
    label_snapshot: Mapped[str] = mapped_column(String(160), nullable=False)
    selection_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    score_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "combination_id"],
            ["variation_combinations.workspace_id", "variation_combinations.project_id", "variation_combinations.id"],
            ondelete="CASCADE",
            name="fk_variation_combination_component_member_combination",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_id"],
            [
                "variation_prompt_components.workspace_id",
                "variation_prompt_components.project_id",
                "variation_prompt_components.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_combination_component_member_component",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_revision_id"],
            [
                "variation_prompt_component_revisions.workspace_id",
                "variation_prompt_component_revisions.project_id",
                "variation_prompt_component_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_combination_component_member_revision",
        ),
        CheckConstraint(
            "(scope_kind = 'scene' AND slot_index = -1) OR (scope_kind = 'slot' AND slot_index BETWEEN 0 AND 7)",
            name="ck_variation_combination_component_member_scope",
        ),
        CheckConstraint(
            "component_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_combination_component_member_checksum"
        ),
        CheckConstraint(
            "selection_mode IN ('random','fixed')", name="ck_variation_combination_component_member_mode"
        ),
        Index(
            "ix_variation_combination_component_members_scope_component_created",
            "workspace_id",
            "project_id",
            "component_id",
            "created_at",
        ),
    )


class VariationPreviewFragmentRevisionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_preview_fragment_revisions"

    preview_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    namespace_path: Mapped[str] = mapped_column(String(512), primary_key=True)
    component_id: Mapped[str] = mapped_column(String(64), nullable=False)
    component_revision_id: Mapped[str] = mapped_column(String(64), nullable=False)
    component_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "preview_id"],
            ["variation_previews.workspace_id", "variation_previews.project_id", "variation_previews.id"],
            ondelete="CASCADE",
            name="fk_variation_preview_fragment_revision_preview",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_id"],
            [
                "variation_prompt_components.workspace_id",
                "variation_prompt_components.project_id",
                "variation_prompt_components.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_preview_fragment_revision_component",
        ),
        ForeignKeyConstraint(
            ["workspace_id", "project_id", "component_revision_id"],
            [
                "variation_prompt_component_revisions.workspace_id",
                "variation_prompt_component_revisions.project_id",
                "variation_prompt_component_revisions.id",
            ],
            ondelete="RESTRICT",
            name="fk_variation_preview_fragment_revision_revision",
        ),
        CheckConstraint(
            "component_checksum ~ '^[a-f0-9]{64}$'", name="ck_variation_preview_fragment_revision_checksum"
        ),
        UniqueConstraint("preview_id", "namespace_path", name="uq_variation_preview_fragment_revision_path"),
        Index(
            "ix_variation_preview_fragment_revisions_scope_component_created",
            "workspace_id",
            "project_id",
            "component_id",
            "created_at",
        ),
    )


class VariationImportReceiptRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "variation_import_receipts"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    source_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    summary_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    applied: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="false")
    __table_args__ = (
        ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_variation_import_receipt_scope_id"),
        UniqueConstraint(
            "principal_id",
            "workspace_id",
            "project_id",
            "idempotency_key",
            name="uq_variation_import_receipt_idempotency",
        ),
        CheckConstraint("length(trim(source_kind)) > 0", name="ck_variation_import_receipt_source_kind"),
        CheckConstraint("source_digest ~ '^[a-f0-9]{64}$'", name="ck_variation_import_receipt_digest"),
        Index(
            "ix_variation_import_receipts_principal_scope_created",
            "principal_id",
            "workspace_id",
            "project_id",
            "created_at",
        ),
    )


# Backwards-compatible integration names.  The canonical table/class names
# above are intentionally concise; adapters written against the earlier
# ``*Record`` naming convention can use these aliases without introducing a
# second ORM mapping or table.
ExternalHandoffRecord = ExternalHandoff
ExternalHandoffPreview = ExternalHandoff
HandoffReceiptRecord = ExternalHandoffReceipt
HandoffReceipt = ExternalHandoffReceipt
HandoffImportRecord = ExternalHandoffImportRecord
CaseBundleRecord = CaseBundle
CaseBundleEntryRecord = CaseBundleEntry
CaseImportPreviewRecord = CaseImportPreview
CaseImportReceipt = CaseReceipt
CaseReceiptRecord = CaseReceipt
CaseImportRecordRecord = CaseImportRecord
RetrievalCaseRecord = RetrievalCase
AnalyticsRollupRecord = AnalyticsRollup
WorkerHeartbeat = WorkerHeartbeatRecord
Preset = PresetRecord
PresetRevision = PresetRevisionRecord
CanvasRecord = Canvas
CanvasRevisionRecord = CanvasRevision
CanvasLayoutRecord = CanvasLayout
CanvasActionRecord = CanvasAction
CanvasEventRecord = CanvasEvent
SkillDefinitionRecord = SkillDefinition
SkillVersionRecord = SkillVersion
VariationPromptComponent = VariationPromptComponentRecord
VariationPromptComponentRevision = VariationPromptComponentRevisionRecord
VariationPromptProgram = VariationPromptProgramRecord
VariationPromptProgramRevision = VariationPromptProgramRevisionRecord
VariationPromptSchema = VariationPromptSchemaRecord
VariationPromptSchemaRevision = VariationPromptSchemaRevisionRecord
VariationPreviewComponentSnapshot = VariationPreviewComponentSnapshotRecord
VariationCombinationComponentMember = VariationCombinationComponentMemberRecord
VariationPreviewFragmentRevision = VariationPreviewFragmentRevisionRecord
VariationImportReceipt = VariationImportReceiptRecord
AssistantSession = AssistantSessionRecord
AssistantTurn = AssistantTurnRecord
EditProposal = EditProposalRecord
CompareRecord = ComparisonSetRecord
CompareSourceSnapshotRecord = ComparisonSourceSnapshotRecord
CompareWinnerReceipt = CompareWinnerReceiptRecord


__all__ = [
    "Asset",
    "AssetDerivative",
    "AnalyticsRollup",
    "AnalyticsRollupRecord",
    "VideoCapabilityRecord",
    "VideoProfileRecord",
    "VideoPlanRecord",
    "VideoPreviewRecord",
    "VideoApplicationRecord",
    "VideoJobRecord",
    "VideoOutputRecord",
    "WorkerHeartbeatRecord",
    "WorkerHeartbeat",
    "PresetRecord",
    "PresetRevisionRecord",
    "Preset",
    "PresetRevision",
    "VariationCandidateRecord",
    "VariationCandidateRevisionRecord",
    "VariationPreviewRecord",
    "VariationPreviewCandidateRecord",
    "VariationCombinationRecord",
    "VariationCombinationMemberRecord",
    "VariationRunBindingRecord",
    "VariationPromptComponentRecord",
    "VariationPromptComponentRevisionRecord",
    "VariationPromptProgramRecord",
    "VariationPromptProgramRevisionRecord",
    "VariationPromptSchemaRecord",
    "VariationPromptSchemaRevisionRecord",
    "VariationPreviewComponentSnapshotRecord",
    "VariationCombinationComponentMemberRecord",
    "VariationPreviewFragmentRevisionRecord",
    "VariationImportReceiptRecord",
    "VariationPromptComponent",
    "VariationPromptComponentRevision",
    "VariationPromptProgram",
    "VariationPromptProgramRevision",
    "VariationPromptSchema",
    "VariationPromptSchemaRevision",
    "VariationPreviewComponentSnapshot",
    "VariationCombinationComponentMember",
    "VariationPreviewFragmentRevision",
    "VariationImportReceipt",
    "AuthRevocationReceipt",
    "AssistantSessionRecord",
    "AssistantSession",
    "AssistantTurnRecord",
    "AssistantTurn",
    "EditProposalRecord",
    "EditProposal",
    "Base",
    "BatchItemRecord",
    "BatchRecord",
    "CaseBundle",
    "CaseBundleRecord",
    "CaseBundleEntry",
    "CaseBundleEntryRecord",
    "CaseImportPreview",
    "CaseImportPreviewRecord",
    "CaseImportRecord",
    "CaseImportRecordRecord",
    "CaseImportReceipt",
    "CaseReceipt",
    "CaseReceiptRecord",
    "Canvas",
    "CanvasRecord",
    "CanvasRevision",
    "CanvasRevisionRecord",
    "CanvasLayout",
    "CanvasLayoutRecord",
    "CanvasAction",
    "CanvasActionRecord",
    "CanvasEvent",
    "CanvasEventRecord",
    "CharacterIdentityPackRecord",
    "CharacterIdentityVersionRecord",
    "IdentityStrategyProfileRecord",
    "CalibrationEvidenceRecord",
    "ComposePlanRecord",
    "ContactSheetRecord",
    "CompareRecord",
    "CompareSourceSnapshotRecord",
    "CompareWinnerReceipt",
    "CompareWinnerReceiptRecord",
    "ComparisonSetRecord",
    "ComparisonSourceSnapshotRecord",
    "FewShotSetRecord",
    "PromptKnowledgeProfileRecord",
    "PromptKnowledgeProfileRevisionRecord",
    "PromptGuideRecord",
    "PromptGuideRevisionRecord",
    "EvaluationRecord",
    "ExecutionManifest",
    "ExternalHandoff",
    "ExternalHandoffRecord",
    "ExternalHandoffPreview",
    "ExternalHandoffImportRecord",
    "ExternalHandoffReceipt",
    "HandoffImportRecord",
    "HandoffReceipt",
    "HandoffReceiptRecord",
    "GalleryItemRecord",
    "LLMEventRecord",
    "H3ApplicationRecord",
    "H3DirectorDraftRecord",
    "H3GuideRevisionRecord",
    "H3PlanJobRecord",
    "H3PlanRecord",
    "H3PreviewRecord",
    "H3ValidationRecord",
    "H3RevisionRecord",
    "PipelinePlanRecord",
    "PipelineSourceRecord",
    "PipelineRunRecord",
    "PipelineStageRunRecord",
    "PipelineManifestRecord",
    "PipelineOutputRecord",
    "LLMProviderRecord",
    "IdempotencyKey",
    "OutboxEvent",
    "Output",
    "OutputVersion",
    "OutputFormatRecord",
    "PolicyVersion",
    "PatternRecord",
    "PatternSetRecord",
    "PatternVersionRecord",
    "PromptDraftRecord",
    "PromptGenerationJobRecord",
    "PromptRevisionRecord",
    "Principal",
    "Project",
    "ProjectCreateIdempotency",
    "ProjectMembership",
    "RetrievalCase",
    "RetrievalCaseRecord",
    "RetrievalProjectionHead",
    "RetrievalRebuildReceipt",
    "RefreshTokenRecord",
    "RefreshTokenFamily",
    "RenderProfileRecord",
    "RevisionRecord",
    "Run",
    "RunAttempt",
    "RunEvent",
    "RunLease",
    "Session",
    "SkillDefinition",
    "SkillDefinitionRecord",
    "SkillVersion",
    "SkillVersionRecord",
    "SystemInstructionRecord",
    "StructuredCommandRecord",
    "StructuredCommandRef",
    "WorkflowCapability",
    "WorkflowDefinition",
    "WorkflowVersion",
    "WorkflowProposalRecord",
    "Workspace",
    "WorkspaceMembership",
]


# ---------------------------------------------------------------------------
# Creative Memory / Generation Experience Memory.
#
# These records intentionally reference canonical Run/OutputVersion identity
# rather than reproducing generation history.  Raw feedback/evidence rows are
# authoritative; lesson/confidence rows are derived projections.

class CreativeMemoryFacetConceptRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_facet_concepts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    canonical: Mapped[str] = mapped_column(String(160), nullable=False)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    synonyms: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    related: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    category: Mapped[str | None] = mapped_column(String(120))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_facet_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "canonical", name="uq_cm_facet_scope_canonical"),
        Index("ix_cm_facet_search", "workspace_id", "project_id", "canonical"),
    )


class CreativeMemoryGoalRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_goals"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    title: Mapped[str] = mapped_column(String(240), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_goal_scope_id"),
        CheckConstraint("modality IN ('image','video','mixed')", name="ck_cm_goal_modality"),
        CheckConstraint("status IN ('active','accepted','rejected','archived')", name="ck_cm_goal_status"),
        Index("ix_cm_goals_scope_updated", "workspace_id", "project_id", "updated_at"),
    )


class CreativeMemoryGoalFacetRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_goal_facets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_label: Mapped[str] = mapped_column(String(160), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        Index("ix_cm_goal_facets_concept", "workspace_id", "project_id", "concept_id", "active"),
        Index("uq_cm_goal_facets_active_concept", "goal_id", "concept_id", unique=True, postgresql_where=active.is_(True)),
    )


class CreativeMemoryInterventionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_interventions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    kind: Mapped[str] = mapped_column(String(48), nullable=False)
    semantic_concept: Mapped[str] = mapped_column(String(160), nullable=False)
    exact_text: Mapped[str | None] = mapped_column(Text)
    canonical_ref_type: Mapped[str | None] = mapped_column(String(80))
    canonical_ref_id: Mapped[str | None] = mapped_column(String(176))
    snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    deprecated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    do_not_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_intervention_scope_id"),
        CheckConstraint("(canonical_ref_type IS NULL) = (canonical_ref_id IS NULL)", name="ck_cm_intervention_ref_pair"),
        Index("ix_cm_interventions_search", "workspace_id", "project_id", "semantic_concept", "deprecated", "do_not_use"),
        Index("ix_cm_interventions_ref", "workspace_id", "project_id", "canonical_ref_type", "canonical_ref_id"),
    )


class CreativeMemoryAttemptRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_attempts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    parent_attempt_id: Mapped[str | None] = mapped_column(String(64))
    run_id: Mapped[str | None] = mapped_column(String(64))
    output_version_id: Mapped[str | None] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(16), nullable=False)
    final_prompt_snapshot: Mapped[str] = mapped_column(Text, nullable=False, default="")
    negative_prompt_snapshot: Mapped[str] = mapped_column(Text, nullable=False, default="")
    context_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    used_memory_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    exploration_intervention_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "parent_attempt_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_attempt_scope_id"),
        CheckConstraint("modality IN ('image','video')", name="ck_cm_attempt_modality"),
        Index("ix_cm_attempt_goal", "workspace_id", "project_id", "goal_id", "created_at"),
        Index("ix_cm_attempt_run", "workspace_id", "project_id", "run_id", "output_version_id"),
    )


class CreativeMemoryAttemptInterventionRecord(Base):
    __tablename__ = "creative_memory_attempt_interventions"
    attempt_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    intervention_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source: Mapped[str] = mapped_column(String(24), primary_key=True, default="user")
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "intervention_id"], ["creative_memory_interventions.workspace_id", "creative_memory_interventions.project_id", "creative_memory_interventions.id"], ondelete="RESTRICT"),
        CheckConstraint("source IN ('user','memory','assistant','preset','prompt_library','exploration')", name="ck_cm_attempt_intervention_source"),
    )


class CreativeMemoryFeedbackEventRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_feedback_events"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_id: Mapped[str | None] = mapped_column(String(64))
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    evaluator_type: Mapped[str] = mapped_column(String(24), nullable=False)
    parser_provider: Mapped[str | None] = mapped_column(String(80))
    parser_model: Mapped[str | None] = mapped_column(String(160))
    parser_revision: Mapped[str | None] = mapped_column(String(160))
    parser_confidence: Mapped[float | None] = mapped_column(Float)
    evidence_quality: Mapped[str] = mapped_column(String(40), nullable=False)
    supersedes_id: Mapped[str | None] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    superseded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "supersedes_id"], ["creative_memory_feedback_events.workspace_id", "creative_memory_feedback_events.project_id", "creative_memory_feedback_events.id"], ondelete="SET NULL"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_feedback_scope_id"),
        CheckConstraint("status IN ('active','superseded','deleted')", name="ck_cm_feedback_status"),
        Index("ix_cm_feedback_goal", "workspace_id", "project_id", "goal_id", "created_at"),
    )


class CreativeMemoryFeedbackClaimRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_feedback_claims"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    feedback_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    desired_change: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    scope_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "feedback_id"], ["creative_memory_feedback_events.workspace_id", "creative_memory_feedback_events.project_id", "creative_memory_feedback_events.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_claim_scope_id"),
        CheckConstraint("status IN ('active','superseded','deleted')", name="ck_cm_claim_status"),
    )


class CreativeMemoryClaimInterventionRecord(Base):
    __tablename__ = "creative_memory_claim_interventions"
    claim_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    intervention_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "claim_id"], ["creative_memory_feedback_claims.workspace_id", "creative_memory_feedback_claims.project_id", "creative_memory_feedback_claims.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "intervention_id"], ["creative_memory_interventions.workspace_id", "creative_memory_interventions.project_id", "creative_memory_interventions.id"], ondelete="RESTRICT"),
    )


class CreativeMemoryFacetEvaluationRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_facet_evaluations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_id: Mapped[str | None] = mapped_column(String(64))
    feedback_id: Mapped[str | None] = mapped_column(String(64))
    claim_id: Mapped[str | None] = mapped_column(String(64))
    pairwise_id: Mapped[str | None] = mapped_column(String(64))
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluator_type: Mapped[str] = mapped_column(String(24), nullable=False)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    score: Mapped[float | None] = mapped_column(Float)
    preference: Mapped[str | None] = mapped_column(String(8))
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    scope_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "feedback_id"], ["creative_memory_feedback_events.workspace_id", "creative_memory_feedback_events.project_id", "creative_memory_feedback_events.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "claim_id"], ["creative_memory_feedback_claims.workspace_id", "creative_memory_feedback_claims.project_id", "creative_memory_feedback_claims.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_eval_scope_id"),
        Index("ix_cm_eval_facet", "workspace_id", "project_id", "concept_id", "evaluator_type", "status", "created_at"),
    )


class CreativeMemoryEvidenceRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_evidence"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_id: Mapped[str | None] = mapped_column(String(64))
    feedback_id: Mapped[str | None] = mapped_column(String(64))
    claim_id: Mapped[str | None] = mapped_column(String(64))
    pairwise_id: Mapped[str | None] = mapped_column(String(64))
    evaluation_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    verdict: Mapped[str] = mapped_column(String(16), nullable=False)
    evaluator_type: Mapped[str] = mapped_column(String(24), nullable=False)
    quality: Mapped[str] = mapped_column(String(40), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "feedback_id"], ["creative_memory_feedback_events.workspace_id", "creative_memory_feedback_events.project_id", "creative_memory_feedback_events.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "claim_id"], ["creative_memory_feedback_claims.workspace_id", "creative_memory_feedback_claims.project_id", "creative_memory_feedback_claims.id"], ondelete="SET NULL"),
        ForeignKeyConstraint(["workspace_id", "project_id", "evaluation_id"], ["creative_memory_facet_evaluations.workspace_id", "creative_memory_facet_evaluations.project_id", "creative_memory_facet_evaluations.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_evidence_scope_id"),
        CheckConstraint("status IN ('active','superseded','deprecated')", name="ck_cm_evidence_status"),
        Index("ix_cm_evidence_retrieval", "workspace_id", "project_id", "concept_id", "status", "verdict", "created_at"),
    )


class CreativeMemoryAttributionRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_attributions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    evidence_id: Mapped[str] = mapped_column(String(64), nullable=False)
    intervention_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="hypothesis")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "evidence_id"], ["creative_memory_evidence.workspace_id", "creative_memory_evidence.project_id", "creative_memory_evidence.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "intervention_id"], ["creative_memory_interventions.workspace_id", "creative_memory_interventions.project_id", "creative_memory_interventions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_attr_scope_id"),
        Index("ix_cm_attr_intervention", "workspace_id", "project_id", "intervention_id", "concept_id", "status"),
    )


class CreativeMemoryLessonRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_lessons"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    statement: Mapped[str] = mapped_column(Text, nullable=False)
    scope_kind: Mapped[str] = mapped_column(String(24), nullable=False, default="general")
    scope_ref_id: Mapped[str | None] = mapped_column(String(176))
    applicable_context: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    provenance_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    pinned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    do_not_use: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_by: Mapped[str] = mapped_column(String(24), nullable=False, default="human")
    updated_by: Mapped[str] = mapped_column(String(24), nullable=False, default="human")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    last_recomputed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_lesson_scope_id"),
        CheckConstraint("status IN ('active','stale','deprecated')", name="ck_cm_lesson_status"),
        CheckConstraint("(scope_kind='general' AND scope_ref_id IS NULL) OR (scope_kind<>'general' AND scope_ref_id IS NOT NULL)", name="ck_cm_lesson_scope"),
        Index("ix_cm_lesson_retrieval", "workspace_id", "project_id", "status", "do_not_use", "pinned", "updated_at"),
    )


class CreativeMemoryLessonFacetRecord(Base):
    __tablename__ = "creative_memory_lesson_facets"
    lesson_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    concept_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "lesson_id"], ["creative_memory_lessons.workspace_id", "creative_memory_lessons.project_id", "creative_memory_lessons.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
    )


class CreativeMemoryLessonEvidenceRecord(Base):
    __tablename__ = "creative_memory_lesson_evidence"
    lesson_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    evidence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    relation: Mapped[str] = mapped_column(String(16), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "lesson_id"], ["creative_memory_lessons.workspace_id", "creative_memory_lessons.project_id", "creative_memory_lessons.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "evidence_id"], ["creative_memory_evidence.workspace_id", "creative_memory_evidence.project_id", "creative_memory_evidence.id"], ondelete="RESTRICT"),
        CheckConstraint("relation IN ('supporting','contradictory')", name="ck_cm_lesson_evidence_relation"),
    )


class CreativeMemoryPairwiseRecord(Base, CreatedMixin, ScopeMixin):
    __tablename__ = "creative_memory_pairwise"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    goal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_a_id: Mapped[str] = mapped_column(String(64), nullable=False)
    attempt_b_id: Mapped[str] = mapped_column(String(64), nullable=False)
    output_a_version_id: Mapped[str | None] = mapped_column(String(64))
    output_b_version_id: Mapped[str | None] = mapped_column(String(64))
    overall_preference: Mapped[str | None] = mapped_column(String(8))
    free_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    quality: Mapped[str] = mapped_column(String(40), nullable=False)
    controlled_conditions: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "goal_id"], ["creative_memory_goals.workspace_id", "creative_memory_goals.project_id", "creative_memory_goals.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_a_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "attempt_b_id"], ["creative_memory_attempts.workspace_id", "creative_memory_attempts.project_id", "creative_memory_attempts.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_a_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_b_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_cm_pairwise_scope_id"),
    )


class CreativeMemoryPairwiseFacetRecord(Base):
    __tablename__ = "creative_memory_pairwise_facets"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False)
    project_id: Mapped[str] = mapped_column(String(64), nullable=False)
    pairwise_id: Mapped[str] = mapped_column(String(64), nullable=False)
    concept_id: Mapped[str] = mapped_column(String(64), nullable=False)
    preference: Mapped[str] = mapped_column(String(8), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id", "pairwise_id"], ["creative_memory_pairwise.workspace_id", "creative_memory_pairwise.project_id", "creative_memory_pairwise.id"], ondelete="CASCADE"),
        ForeignKeyConstraint(["workspace_id", "project_id", "concept_id"], ["creative_memory_facet_concepts.workspace_id", "creative_memory_facet_concepts.project_id", "creative_memory_facet_concepts.id"], ondelete="RESTRICT"),
        UniqueConstraint("pairwise_id", "concept_id", name="uq_cm_pairwise_facet"),
    )


class TagDictionaryEntryRecord(Base):
    """Workspace vocabulary for prompt autocomplete (migration 0053).

    Rows hold custom/imported entries and workspace overrides (favorite,
    hidden) of the packaged starter set.  ``search_text`` is a derived,
    case-folded projection of name and aliases used for candidate lookup.
    """

    __tablename__ = "tag_dictionary_entries"
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), primary_key=True)
    category: Mapped[str] = mapped_column(String(16), nullable=False)
    aliases: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list)
    ja_aliases: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    related: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list)
    post_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    favorite: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    sources: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, server_default="{}")
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="active")
    search_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        CheckConstraint(
            "category IN ('general','character','copyright','artist','meta','style','quality','rating','custom')",
            name="ck_tag_dictionary_category",
        ),
        CheckConstraint("source IN ('builtin','custom','imported')", name="ck_tag_dictionary_source"),
        CheckConstraint("status IN ('active','deleted')", name="ck_tag_dictionary_status"),
        CheckConstraint("post_count >= 0", name="ck_tag_dictionary_post_count"),
        CheckConstraint("jsonb_typeof(sources) = 'object'", name="ck_tag_dictionary_sources_object"),
        CheckConstraint(
            "jsonb_typeof(aliases)='array' AND jsonb_typeof(ja_aliases)='array' AND jsonb_typeof(related)='array'",
            name="ck_tag_dictionary_arrays",
        ),
        Index("ix_tag_dictionary_rank", "workspace_id", "status", "favorite", "post_count"),
    )


class PrevisVideoSessionRecord(Base, CreatedMixin, ScopeMixin):
    """制作の編集状態のみ。実行状態は既存Runを正本とする。"""
    __tablename__ = "previs_video_sessions"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    principal_id: Mapped[str] = mapped_column(ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(256), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False, default=1, server_default="1")
    document_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    __table_args__ = (
        ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="RESTRICT"),
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_previs_session_scope_id"),
        UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_previs_session_idempotency"),
        CheckConstraint("revision > 0", name="ck_previs_session_revision"),
        Index("ix_previs_session_scope_updated", "workspace_id", "project_id", "updated_at"),
    )


class PrevisVideoStageRecord(Base, CreatedMixin, ScopeMixin):
    """素材・承認・候補の版を保持する。独自queue/leaseは持たない。"""
    __tablename__ = "previs_video_stages"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(16), nullable=False)
    request_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    dependency_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    output_version_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    depth_stage_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    snapshot_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    __table_args__ = (
        UniqueConstraint("workspace_id", "project_id", "id", name="uq_previs_stage_scope_id"),
        UniqueConstraint("workspace_id", "project_id", "run_id", name="uq_previs_stage_run"),
        ForeignKeyConstraint(["workspace_id", "project_id", "session_id"], ["previs_video_sessions.workspace_id", "previs_video_sessions.project_id", "previs_video_sessions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "run_id"], ["runs.workspace_id", "runs.project_id", "runs.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "output_version_id"], ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"], ondelete="RESTRICT"),
        ForeignKeyConstraint(["workspace_id", "project_id", "depth_stage_id"], ["previs_video_stages.workspace_id", "previs_video_stages.project_id", "previs_video_stages.id"], ondelete="RESTRICT"),
        CheckConstraint("stage IN ('previs','depth','final')", name="ck_previs_stage_kind"),
        Index("ix_previs_stage_dependencies", "workspace_id", "project_id", "session_id", "dependency_digest"),
    )
