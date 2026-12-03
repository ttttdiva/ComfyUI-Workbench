"""Durable three-stage Pipeline plans, runs, manifests and CAS outputs.

The ``pipeline_outputs`` table is the physical PipelineIntermediate receipt
store (the public contract calls these rows ``pipeline_intermediates``).
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0008_pipeline"
down_revision: str | None = "0007_h3_assistant"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Pipeline migrations require PostgreSQL 16")
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_plans (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            pattern_ref_json JSONB NOT NULL,
            stage_contracts_json JSONB NOT NULL,
            plan_json JSONB NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            plan_checksum VARCHAR(64) NOT NULL CHECK (plan_checksum ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_sources (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            ref_type VARCHAR(32) NOT NULL,
            ref_id VARCHAR(64) NOT NULL,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, ref_type, ref_id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_runs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            pipeline_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64) NOT NULL,
            parent_run_id VARCHAR(64),
            status VARCHAR(24) NOT NULL CHECK (status IN ('draft','queued','running','succeeded','failed','cancelled','quarantined')),
            request_checksum VARCHAR(64) NOT NULL CHECK (request_checksum ~ '^[a-f0-9]{64}$'),
            idempotency_key VARCHAR(256) NOT NULL,
            identity_ref_json JSONB NOT NULL,
            run_json JSONB NOT NULL,
            fencing_token INTEGER NOT NULL DEFAULT 0,
            lease_owner VARCHAR(64),
            lease_expires_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, pipeline_id) REFERENCES pipeline_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_stage_runs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            pipeline_run_id VARCHAR(64) NOT NULL,
            stage_index INTEGER NOT NULL CHECK (stage_index BETWEEN 1 AND 3),
            status VARCHAR(24) NOT NULL,
            stage_json JSONB NOT NULL,
            fencing_token INTEGER NOT NULL DEFAULT 0,
            lease_owner VARCHAR(64),
            lease_expires_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, pipeline_run_id) REFERENCES pipeline_runs(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (pipeline_run_id, stage_index)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_manifests (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            pipeline_run_id VARCHAR(64) NOT NULL,
            stage_run_id VARCHAR(64) NOT NULL,
            manifest_checksum VARCHAR(64) NOT NULL CHECK (manifest_checksum ~ '^[a-f0-9]{64}$'),
            parent_manifest_id VARCHAR(64),
            manifest_json JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, pipeline_run_id) REFERENCES pipeline_runs(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, stage_run_id) REFERENCES pipeline_stage_runs(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (pipeline_run_id, stage_run_id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS pipeline_outputs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            pipeline_run_id VARCHAR(64) NOT NULL,
            stage_run_id VARCHAR(64) NOT NULL,
            manifest_id VARCHAR(64) NOT NULL,
            asset_id VARCHAR(64) NOT NULL,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            output_json JSONB NOT NULL,
            pinned BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, pipeline_run_id) REFERENCES pipeline_runs(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, stage_run_id) REFERENCES pipeline_stage_runs(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, manifest_id) REFERENCES pipeline_manifests(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (pipeline_run_id, stage_run_id, checksum)
        )"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Pipeline migrations require PostgreSQL 16")
    for table in ("pipeline_outputs", "pipeline_manifests", "pipeline_stage_runs", "pipeline_runs", "pipeline_sources", "pipeline_plans"):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
