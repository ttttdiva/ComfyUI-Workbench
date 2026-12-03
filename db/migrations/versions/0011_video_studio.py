"""Standalone non-H3 Video Studio plans, previews, applications and jobs."""

from collections.abc import Sequence

from alembic import op


revision: str = "0011_video_studio"
down_revision: str | None = "0010_transfer_retrieval"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Video Studio migrations require PostgreSQL 16")

    op.execute(
        """CREATE TABLE IF NOT EXISTS video_capabilities (
            id VARCHAR(64) PRIMARY KEY,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            name VARCHAR(80) NOT NULL,
            label VARCHAR(160) NOT NULL,
            kind VARCHAR(32) NOT NULL,
            enabled BOOLEAN NOT NULL DEFAULT FALSE,
            verification VARCHAR(16) NOT NULL DEFAULT 'unverified',
            workflow_selector_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_version_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            render_profile_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            generation_model_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            adapter_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            pipeline_preset_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            supported_binding_roles_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            observed_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (workspace_id, project_id, name)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_profiles (
            id VARCHAR(64) PRIMARY KEY,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            label VARCHAR(160) NOT NULL,
            purpose VARCHAR(32) NOT NULL DEFAULT 'video_prompt' CHECK (purpose = 'video_prompt'),
            workflow_selector_id VARCHAR(64) NOT NULL,
            workflow_version_id VARCHAR(64) NOT NULL,
            render_profile_id VARCHAR(64) NOT NULL,
            generation_model_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            adapter_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            pipeline_preset_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            supported_binding_roles_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            supported_codecs_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            supports_audio BOOLEAN NOT NULL DEFAULT FALSE,
            supports_poster BOOLEAN NOT NULL DEFAULT TRUE,
            verification VARCHAR(16) NOT NULL DEFAULT 'unverified',
            enabled BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_plans (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            purpose VARCHAR(32) NOT NULL DEFAULT 'video_prompt' CHECK (purpose = 'video_prompt'),
            mode VARCHAR(16) NOT NULL CHECK (mode IN ('natural','manual')),
            natural_request TEXT,
            prompt TEXT NOT NULL DEFAULT '',
            provider_id VARCHAR(64),
            model_id VARCHAR(96),
            version_refs_json JSONB,
            workflow_selector_id VARCHAR(64) NOT NULL,
            workflow_version_id VARCHAR(64) NOT NULL,
            render_profile_id VARCHAR(64) NOT NULL,
            generation_model_id VARCHAR(96) NOT NULL,
            adapter_id VARCHAR(96),
            workflow_selection_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            media_settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            plan_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            prompt_job_id VARCHAR(64),
            prompt_draft_id VARCHAR(64),
            prompt_revision_id VARCHAR(64),
            prompt_input_checksum VARCHAR(64),
            prompt_output_json JSONB,
            prompt_provenance_json JSONB,
            status VARCHAR(16) NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','previewed','validated','applied','queued','failed')),
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            plan_checksum VARCHAR(64) NOT NULL CHECK (plan_checksum ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_previews (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL,
            purpose VARCHAR(32) NOT NULL DEFAULT 'video_prompt' CHECK (purpose = 'video_prompt'),
            prompt TEXT NOT NULL,
            workflow_selection_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            media_settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            plan_checksum VARCHAR(64) NOT NULL CHECK (plan_checksum ~ '^[a-f0-9]{64}$'),
            preview_checksum VARCHAR(64) NOT NULL CHECK (preview_checksum ~ '^[a-f0-9]{64}$'),
            validation_state VARCHAR(16) NOT NULL DEFAULT 'pending' CHECK (validation_state IN ('pending','valid','invalid')),
            validation_errors_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            rendered_preview TEXT NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, plan_id) REFERENCES video_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, plan_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_applications (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL,
            preview_id VARCHAR(64),
            job_id VARCHAR(64),
            purpose VARCHAR(32) NOT NULL DEFAULT 'video_prompt' CHECK (purpose = 'video_prompt'),
            prompt TEXT NOT NULL DEFAULT '',
            workflow_selection_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            asset_bindings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            media_settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            status VARCHAR(24) NOT NULL DEFAULT 'awaiting_confirmation' CHECK (status IN ('awaiting_confirmation','confirmed','rejected')),
            proposal_checksum VARCHAR(64) NOT NULL CHECK (proposal_checksum ~ '^[a-f0-9]{64}$'),
            semantic_diff_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            idempotency_key VARCHAR(256) NOT NULL,
            run_id VARCHAR(64),
            confirmed_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, plan_id) REFERENCES video_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, preview_id) REFERENCES video_previews(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_jobs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL,
            application_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64) NOT NULL,
            purpose VARCHAR(32) NOT NULL DEFAULT 'video_prompt' CHECK (purpose = 'video_prompt'),
            status VARCHAR(24) NOT NULL DEFAULT 'queued' CHECK (status IN ('draft','queued','claimed','running','output_pending','succeeded','failed','cancel_requested','cancelled','quarantined')),
            progress DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
            attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
            fencing_token INTEGER NOT NULL DEFAULT 0,
            lease_owner VARCHAR(160),
            lease_expires_at TIMESTAMPTZ,
            cancel_requested BOOLEAN NOT NULL DEFAULT FALSE,
            output_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            error_code VARCHAR(80),
            retry_of_job_id VARCHAR(64),
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            idempotency_key VARCHAR(256) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, plan_id) REFERENCES video_plans(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, application_id) REFERENCES video_applications(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, run_id) REFERENCES runs(workspace_id, project_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS video_outputs (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            job_id VARCHAR(64) NOT NULL,
            asset_id VARCHAR(64) NOT NULL,
            output_version_id VARCHAR(64) NOT NULL,
            run_id VARCHAR(64) NOT NULL,
            manifest_id VARCHAR(64) NOT NULL,
            version INTEGER NOT NULL DEFAULT 1,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            mime_type VARCHAR(127) NOT NULL,
            duration_ms INTEGER NOT NULL CHECK (duration_ms > 0),
            fps DOUBLE PRECISION NOT NULL CHECK (fps > 0),
            codec VARCHAR(32) NOT NULL,
            audio_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            poster_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            lineage_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            content_url VARCHAR(512) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, job_id) REFERENCES video_jobs(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, asset_id) REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (workspace_id, project_id, checksum)
        )"""
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_video_jobs_scope_created ON video_jobs (workspace_id, project_id, created_at, id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_video_outputs_scope_created ON video_outputs (workspace_id, project_id, created_at, id)")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Video Studio migrations require PostgreSQL 16")
    for table in ("video_outputs", "video_jobs", "video_applications", "video_previews", "video_plans", "video_profiles", "video_capabilities"):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
