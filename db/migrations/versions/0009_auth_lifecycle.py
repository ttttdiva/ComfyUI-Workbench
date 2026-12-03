"""Durable access/refresh credential lifecycle.

Refresh credentials are represented only by their HMAC digest.  The
append-only ``refresh_token_records`` table keeps consumed generations so a
replay after an API restart can revoke the complete family.  Access and
refresh expiry are split on ``sessions``; ``expires_at`` from the foundation
revision is retained as a compatibility column for older scope resolvers.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0009_auth_lifecycle"
down_revision: str | None = "0008_pipeline"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Auth lifecycle migrations require PostgreSQL 16")

    # The foundation already has the hash columns.  Split expiry columns are
    # added independently so an upgraded installation is safe as well as a
    # clean install (where 0001 metadata may already include them).
    op.execute("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS access_expires_at TIMESTAMPTZ")
    op.execute("ALTER TABLE sessions ADD COLUMN IF NOT EXISTS refresh_expires_at TIMESTAMPTZ")
    op.execute(
        "UPDATE sessions SET access_expires_at = COALESCE(access_expires_at, expires_at), "
        "refresh_expires_at = COALESCE(refresh_expires_at, expires_at)"
    )
    op.execute("ALTER TABLE sessions ALTER COLUMN access_expires_at SET NOT NULL")
    op.execute("ALTER TABLE sessions ALTER COLUMN refresh_expires_at SET NOT NULL")

    # Hash-only refresh rotation history.  ``used_at`` is intentionally not
    # deleted when a token rotates; its presence (or a stale generation) is
    # the durable reuse signal after restart.  Foreign keys and unique/index
    # constraints enforce the family/session topology in PostgreSQL.
    op.execute(
        """CREATE TABLE IF NOT EXISTS refresh_token_records (
            token_hash VARCHAR(64) PRIMARY KEY
                CHECK (token_hash ~ '^[a-f0-9]{64}$'),
            session_id VARCHAR(64) NOT NULL,
            refresh_family_id VARCHAR(64) NOT NULL,
            generation INTEGER NOT NULL CHECK (generation >= 0),
            expires_at TIMESTAMPTZ NOT NULL,
            used_at TIMESTAMPTZ,
            revoked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_refresh_token_records_hash UNIQUE (token_hash),
            CONSTRAINT fk_refresh_token_records_session
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
            CONSTRAINT fk_refresh_token_records_family
                FOREIGN KEY (refresh_family_id) REFERENCES refresh_token_families(id) ON DELETE CASCADE
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_refresh_token_records_session "
        "ON refresh_token_records (session_id, generation)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_refresh_token_records_family "
        "ON refresh_token_records (refresh_family_id, generation)"
    )

    # Revocation responses are idempotent across API workers/restarts.  The
    # request digest is computed from the typed action/target/reason payload;
    # no bearer or refresh credential is copied into this receipt table.
    op.execute(
        """CREATE TABLE IF NOT EXISTS auth_revocation_receipts (
            receipt_id VARCHAR(64) PRIMARY KEY,
            action VARCHAR(16) NOT NULL CHECK (action IN ('session','family')),
            session_id VARCHAR(64),
            family_id VARCHAR(64),
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64),
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            revoked BOOLEAN NOT NULL,
            generation INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
            revoked_at TIMESTAMPTZ,
            reason VARCHAR(200),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_auth_revoke_principal
                FOREIGN KEY (principal_id) REFERENCES principals(id) ON DELETE CASCADE,
            CONSTRAINT fk_auth_revoke_session
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE SET NULL,
            CONSTRAINT fk_auth_revoke_family
                FOREIGN KEY (family_id) REFERENCES refresh_token_families(id) ON DELETE SET NULL,
            CONSTRAINT fk_auth_revoke_scope
                FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_auth_revoke_scope_idempotency
                UNIQUE (principal_id, workspace_id, project_id, action, idempotency_key)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_auth_revoke_target "
        "ON auth_revocation_receipts (action, session_id, family_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_auth_revoke_principal "
        "ON auth_revocation_receipts (principal_id, created_at)"
    )
    # PostgreSQL treats NULLs as distinct in a regular UNIQUE constraint;
    # ``COALESCE`` closes that gap for workspace-level (project=NULL)
    # idempotency keys while retaining the ORM-visible scoped constraint.
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_auth_revoke_scope_idempotency_nd "
        "ON auth_revocation_receipts "
        "(principal_id, workspace_id, COALESCE(project_id, ''), action, idempotency_key)"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Auth lifecycle migrations require PostgreSQL 16")
    op.execute("DROP TABLE IF EXISTS auth_revocation_receipts CASCADE")
    op.execute("DROP TABLE IF EXISTS refresh_token_records CASCADE")
    op.execute("ALTER TABLE sessions DROP COLUMN IF EXISTS access_expires_at")
    op.execute("ALTER TABLE sessions DROP COLUMN IF EXISTS refresh_expires_at")
