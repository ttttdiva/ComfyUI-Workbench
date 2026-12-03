"""Durable MiniMax H3 Assistant plans, previews, revisions, and applications.

H3 uses PostgreSQL only.  The migration keeps guide revisions global and all
 *user-owned lineage scoped by ``(workspace_id, project_id)``.  JSON columns
 contain typed plan data/asset bindings, never raw workflow graphs or paths.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0007_h3_assistant"
down_revision: str | None = "0006_prompt_revision_snapshot_repair"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _constraint(name: str, table: str, definition: str) -> None:
    """Create or normalize a named forward-lineage constraint.

    ``0001`` from an older checkout could have created H3 tables from the
    complete ORM metadata.  A same-name FK from another table must not make us
    skip the repair, and a same-table FK with a different target/deferrability
    must be replaced with the migration's canonical definition.
    """

    expected = " ".join(definition.split()).lower()
    op.execute(
        f"""DO $$
        DECLARE existing_oid OID;
        BEGIN
            SELECT c.oid INTO existing_oid
            FROM pg_constraint AS c
            WHERE c.conname = '{name}'
              AND c.conrelid = format('%I.%I', current_schema(), '{table}')::regclass;
            IF existing_oid IS NULL THEN
                ALTER TABLE {table} ADD CONSTRAINT {name} {definition};
            ELSIF regexp_replace(lower(pg_get_constraintdef(existing_oid, true)), '[[:space:]]+', ' ', 'g')
                  <> '{expected}' THEN
                ALTER TABLE {table} DROP CONSTRAINT {name};
                ALTER TABLE {table} ADD CONSTRAINT {name} {definition};
            END IF;
        END $$"""
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 Assistant migrations require PostgreSQL 16")

    # Shared Queue/Gallery hydration needs the immutable, already-sanitized
    # request snapshot to expose H3 purpose/application/revision lineage after
    # an API or worker restart.  The IF NOT EXISTS form is safe for operators
    # who applied an earlier development revision of 0007.
    op.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS request_json JSONB NOT NULL DEFAULT '{}'::jsonb")

    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_guide_revisions (
            id VARCHAR(64) PRIMARY KEY,
            guide_type VARCHAR(16) NOT NULL CHECK (guide_type IN ('base','reference')),
            version INTEGER NOT NULL CHECK (version >= 1),
            source VARCHAR(128) NOT NULL,
            source_checksum VARCHAR(64) NOT NULL CHECK (source_checksum ~ '^[a-f0-9]{64}$'),
            status VARCHAR(16) NOT NULL DEFAULT 'active' CHECK (status IN ('active','superseded')),
            retrieved_at TIMESTAMPTZ NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (guide_type, version),
            UNIQUE (guide_type, source_checksum)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_plan_jobs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('base','reference')),
            purpose VARCHAR(32) NOT NULL CHECK (purpose IN ('h3_base','h3_reference')),
            mode VARCHAR(8), natural_request TEXT NOT NULL,
            asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_controls_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            provider_id VARCHAR(64) NOT NULL, model_id VARCHAR(96) NOT NULL,
            guide_revision_id VARCHAR(64) NOT NULL REFERENCES h3_guide_revisions(id) ON DELETE RESTRICT,
            generic_job_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL,
            status VARCHAR(20) NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','succeeded','failed','cancelled')),
            error_code VARCHAR(64), request_digest VARCHAR(64) NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL, reuse_source_revision_id VARCHAR(64),
            attempt INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
            lease_owner VARCHAR(64), fencing_token INTEGER NOT NULL DEFAULT 0,
            lease_expires_at TIMESTAMPTZ, heartbeat_at TIMESTAMPTZ,
            cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, generic_job_id) REFERENCES llm_prompt_generation_jobs(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_plans (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('base','reference')),
            purpose VARCHAR(32) NOT NULL CHECK (purpose IN ('h3_base','h3_reference')),
            provider_id VARCHAR(64) NOT NULL, model_id VARCHAR(96) NOT NULL,
            guide_revision_id VARCHAR(64) NOT NULL REFERENCES h3_guide_revisions(id) ON DELETE RESTRICT,
            natural_request TEXT NOT NULL, asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_controls_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            content_json JSONB, current_revision_id VARCHAR(64), generic_job_id VARCHAR(64), prompt_draft_id VARCHAR(64),
            status VARCHAR(20) NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','previewed','validated','applied','rejected')),
            plan_checksum VARCHAR(64) NOT NULL CHECK (plan_checksum ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, generic_job_id) REFERENCES llm_prompt_generation_jobs(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, prompt_draft_id) REFERENCES llm_prompt_drafts(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_previews (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL, kind VARCHAR(16) NOT NULL,
            exact_output TEXT NOT NULL, internal_plan_checksum VARCHAR(64) NOT NULL,
            guide_revision_id VARCHAR(64) NOT NULL REFERENCES h3_guide_revisions(id) ON DELETE RESTRICT,
            validation_state VARCHAR(16) NOT NULL DEFAULT 'pending' CHECK (validation_state IN ('pending','valid','invalid')),
            idempotency_key VARCHAR(256), request_digest VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, plan_id) REFERENCES h3_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, plan_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_validations (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
            preview_id VARCHAR(64) NOT NULL, valid BOOLEAN NOT NULL,
            errors_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            guide_revision_id VARCHAR(64) NOT NULL REFERENCES h3_guide_revisions(id) ON DELETE RESTRICT,
            idempotency_key VARCHAR(256), request_digest VARCHAR(64),
            validator_version VARCHAR(64) NOT NULL, validated_plan_checksum VARCHAR(64) NOT NULL CHECK (validated_plan_checksum ~ '^[a-f0-9]{64}$'),
            validated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, preview_id) REFERENCES h3_previews(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, preview_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_revisions (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL, preview_id VARCHAR(64), revision INTEGER NOT NULL,
            content_json JSONB NOT NULL, asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            exact_output TEXT NOT NULL,
            output_checksum VARCHAR(64) NOT NULL, plan_checksum VARCHAR(64) NOT NULL,
            provider_id VARCHAR(64) NOT NULL, model_id VARCHAR(96) NOT NULL,
            guide_revision_id VARCHAR(64) NOT NULL REFERENCES h3_guide_revisions(id) ON DELETE RESTRICT,
            parent_revision_id VARCHAR(64), reuse_source_revision_id VARCHAR(64), idempotency_key VARCHAR(256), request_digest VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, plan_id) REFERENCES h3_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, preview_id) REFERENCES h3_previews(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, parent_revision_id) REFERENCES h3_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, reuse_source_revision_id) REFERENCES h3_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id), UNIQUE (workspace_id, project_id, plan_id, revision),
            UNIQUE (principal_id, workspace_id, project_id, plan_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_applications (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
            revision_id VARCHAR(64) NOT NULL, workflow_selector_id VARCHAR(64) NOT NULL,
            workflow_proposal_id VARCHAR(64) NOT NULL, proposal_checksum VARCHAR(64),
            semantic_diff_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            named_inputs_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            reference_bindings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_controls_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            status VARCHAR(24) NOT NULL DEFAULT 'awaiting_confirmation' CHECK (status IN ('awaiting_confirmation','confirmed','rejected')),
            run_id VARCHAR(64), idempotency_key VARCHAR(256) NOT NULL, confirm_idempotency_key VARCHAR(256), request_digest VARCHAR(64), confirmed_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, revision_id) REFERENCES h3_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, workflow_proposal_id) REFERENCES llm_workflow_proposals(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, run_id) REFERENCES runs(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id), UNIQUE (workspace_id, project_id, revision_id, idempotency_key),
            UNIQUE (principal_id, workspace_id, project_id, revision_id, idempotency_key)
        )"""
    )

    # Development databases may already contain an early 0007 table shape;
    # bring those rows forward without rewriting immutable JSON snapshots.
    op.execute("ALTER TABLE h3_revisions ADD COLUMN IF NOT EXISTS asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb")
    op.execute("ALTER TABLE h3_applications ADD COLUMN IF NOT EXISTS asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb, ADD COLUMN IF NOT EXISTS confirm_idempotency_key VARCHAR(256)")
    op.execute("ALTER TABLE h3_plans ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64)")
    op.execute("ALTER TABLE h3_previews ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64)")
    op.execute("ALTER TABLE h3_validations ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64)")
    op.execute("ALTER TABLE h3_revisions ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_h3_preview_idempotency ON h3_previews (principal_id, workspace_id, project_id, plan_id, idempotency_key)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_h3_validation_idempotency ON h3_validations (principal_id, workspace_id, project_id, preview_id, idempotency_key)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_h3_revision_idempotency ON h3_revisions (principal_id, workspace_id, project_id, plan_id, idempotency_key)")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_h3_application_principal_idempotency ON h3_applications (principal_id, workspace_id, project_id, revision_id, idempotency_key)")

    # Forward lineage FKs are added only after all H3 tables exist.
    # Jobs/plans/revisions form an intentional lineage cycle.  Deferring the
    # two forward pointers lets one transaction insert the plan/job and its
    # first revision, then resolve current_revision_id before commit.
    _constraint(
        "fk_h3_job_plan",
        "h3_plan_jobs",
        "FOREIGN KEY (workspace_id, project_id, plan_id) "
        "REFERENCES h3_plans(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED",
    )
    _constraint(
        "fk_h3_job_reuse_revision",
        "h3_plan_jobs",
        "FOREIGN KEY (workspace_id, project_id, reuse_source_revision_id) "
        "REFERENCES h3_revisions(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED",
    )
    _constraint(
        "fk_h3_plan_current_revision",
        "h3_plans",
        "FOREIGN KEY (workspace_id, project_id, current_revision_id) "
        "REFERENCES h3_revisions(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED",
    )

def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 Assistant migrations require PostgreSQL 16")
    for table in ("h3_applications", "h3_revisions", "h3_validations", "h3_previews", "h3_plans", "h3_plan_jobs", "h3_guide_revisions"):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
