"""Durable semantic Canvas workspace and Mini-Agent Skill metadata.

Canvas graph state is append-oriented: the mutable ``canvases`` header points
at immutable ``canvas_revisions`` snapshots while layout and action/event
projections remain separate.  Skill definitions are mutable only through
their latest-version pointer; ``skill_versions`` are checksum-pinned rows.

The migration is PostgreSQL-only and deliberately uses idempotent DDL so a
deployment can be resumed after a failed transaction or a 0018 -> 0019
upgrade.  Cyclic current/latest-version foreign keys are installed after both
participating tables exist.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0019_canvas_workspace"
down_revision: str | None = "0018_h3_director_draft"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_TABLES = (
    "canvas_events",
    "canvas_actions",
    "canvas_layouts",
    "canvas_revisions",
    "canvases",
    "skill_versions",
    "skill_definitions",
)

_PROMPT_PURPOSES = (
    "image_prompt",
    "video_prompt",
    "improve_prompt",
    "h3_base",
    "h3_reference",
    "canvas_plan",
    "text",
    "image",
    "video",
    "audio",
)
_PROMPT_PURPOSE_SQL = ", ".join(f"'{value}'" for value in _PROMPT_PURPOSES)


def _ensure_constraint(name: str, table: str, definition: str) -> None:
    """Add a named constraint once, preserving safe re-upgrades."""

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
            END IF;
        END $$"""
    )


def _upgrade_prompt_canvas_contract() -> None:
    """Broaden the shared Prompt job discriminator for Canvas dispatch.

    The 0016 repair intentionally knows only image/video/H3 purposes.  The
    Canvas agent still uses that durable PromptStore, so 0019 replaces the
    old guard with the server-owned media/purpose matrix rather than allowing
    an unconstrained ad-hoc job row.
    """

    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_purpose")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media_purpose")
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_purpose "
        f"CHECK (purpose IN ({_PROMPT_PURPOSE_SQL}))"
    )
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_media "
        "CHECK (media IN ('image','video','improve','canvas'))"
    )
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_media_purpose "
        "CHECK ((media = 'image' AND purpose = 'image_prompt') OR "
        "(media = 'improve' AND purpose = 'improve_prompt') OR "
        "(media = 'video' AND purpose IN ('video_prompt','h3_base','h3_reference')) OR "
        "(media = 'canvas' AND purpose IN ('canvas_plan','text','image','video','audio')))"
    )


def _upgrade_remote_video_manifest_contract() -> None:
    """Extend the 0017 remote-image manifest discriminator for H3 V2 video."""

    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs")
    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind")
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_kind "
        "CHECK (executor_kind IN ('comfy','remote_image','remote_video'))"
    )
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_refs "
        "CHECK ((executor_kind = 'comfy' AND workflow_definition_id IS NOT NULL AND workflow_version_id IS NOT NULL "
        "AND workflow_hash IS NOT NULL AND compiled_graph_hash IS NOT NULL AND compiler_version IS NOT NULL "
        "AND provider_id IS NULL AND model_id IS NULL) OR "
        "(executor_kind IN ('remote_image','remote_video') AND workflow_definition_id IS NULL "
        "AND workflow_version_id IS NULL AND workflow_hash IS NULL AND compiled_graph_hash IS NULL "
        "AND compiler_version IS NULL AND provider_id IS NOT NULL AND model_id IS NOT NULL))"
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Canvas workspace migration requires PostgreSQL 16")

    _upgrade_prompt_canvas_contract()
    _upgrade_remote_video_manifest_contract()

    # The header is intentionally created before revisions.  Its current
    # revision FK is added below after the revision table exists.
    op.execute(
        """CREATE TABLE IF NOT EXISTS canvases (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            title VARCHAR(240) NOT NULL,
            brief TEXT NOT NULL DEFAULT '',
            status VARCHAR(32) NOT NULL DEFAULT 'active',
            current_revision_id VARCHAR(64),
            current_revision_checksum VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_canvas_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT uq_canvas_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT ck_canvas_status
                CHECK (status IN ('draft','active','completed','archived')),
            CONSTRAINT ck_canvas_current_revision_checksum
                CHECK (current_revision_checksum IS NULL
                    OR current_revision_checksum ~ '^[a-f0-9]{64}$')
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_canvases_scope_principal_updated "
        "ON canvases (workspace_id, project_id, principal_id, updated_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS canvas_revisions (
            id VARCHAR(64) PRIMARY KEY,
            canvas_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            revision INTEGER NOT NULL,
            parent_revision_id VARCHAR(64),
            graph_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            change_summary_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            checksum VARCHAR(64) NOT NULL,
            created_by VARCHAR(16) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_canvas_revision_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_revision_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_revision_canvas FOREIGN KEY (canvas_id)
                REFERENCES canvases(id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_revision_canvas_scope
                FOREIGN KEY (workspace_id, project_id, canvas_id)
                REFERENCES canvases(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_revision_parent FOREIGN KEY (parent_revision_id)
                REFERENCES canvas_revisions(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_revision_parent_scope
                FOREIGN KEY (workspace_id, project_id, parent_revision_id)
                REFERENCES canvas_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT uq_canvas_revision_scope_id
                UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_canvas_revision_number UNIQUE (canvas_id, revision),
            CONSTRAINT uq_canvas_revision_checksum UNIQUE (canvas_id, checksum),
            CONSTRAINT ck_canvas_revision_number CHECK (revision >= 1),
            CONSTRAINT ck_canvas_revision_created_by
                CHECK (created_by IN ('user','agent','system')),
            CONSTRAINT ck_canvas_revision_immutable CHECK (immutable = TRUE),
            CONSTRAINT ck_canvas_revision_checksum_format
                CHECK (checksum ~ '^[a-f0-9]{64}$')
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_canvas_revisions_scope_revision "
        "ON canvas_revisions (workspace_id, project_id, canvas_id, revision)"
    )
    _ensure_constraint(
        "fk_canvas_current_revision_scope",
        "canvases",
        "FOREIGN KEY (workspace_id, project_id, current_revision_id) "
        "REFERENCES canvas_revisions(workspace_id, project_id, id) ON DELETE RESTRICT",
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS canvas_layouts (
            canvas_id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            layout_revision INTEGER NOT NULL DEFAULT 1,
            layout_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_canvas_layout_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_layout_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_layout_canvas FOREIGN KEY (canvas_id)
                REFERENCES canvases(id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_layout_canvas_scope
                FOREIGN KEY (workspace_id, project_id, canvas_id)
                REFERENCES canvases(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT ck_canvas_layout_revision CHECK (layout_revision >= 1)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_canvas_layouts_scope_updated "
        "ON canvas_layouts (workspace_id, project_id, updated_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS canvas_actions (
            id VARCHAR(64) PRIMARY KEY,
            canvas_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            actor_type VARCHAR(16) NOT NULL,
            action_type VARCHAR(64) NOT NULL,
            request_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            request_digest VARCHAR(64) NOT NULL,
            base_revision_id VARCHAR(64),
            base_revision_checksum VARCHAR(64),
            result_revision_id VARCHAR(64),
            result_json JSONB,
            status VARCHAR(32) NOT NULL DEFAULT 'pending',
            idempotency_key VARCHAR(256) NOT NULL,
            error_code VARCHAR(128),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            completed_at TIMESTAMPTZ,
            CONSTRAINT fk_canvas_action_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_action_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_action_canvas FOREIGN KEY (canvas_id)
                REFERENCES canvases(id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_action_canvas_scope
                FOREIGN KEY (workspace_id, project_id, canvas_id)
                REFERENCES canvases(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_action_base_revision_scope
                FOREIGN KEY (workspace_id, project_id, base_revision_id)
                REFERENCES canvas_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_action_result_revision_scope
                FOREIGN KEY (workspace_id, project_id, result_revision_id)
                REFERENCES canvas_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT uq_canvas_action_scope_id
                UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_canvas_action_idempotency
                UNIQUE (principal_id, workspace_id, project_id, idempotency_key),
            CONSTRAINT ck_canvas_action_actor_type
                CHECK (actor_type IN ('user','agent','system')),
            CONSTRAINT ck_canvas_action_request_digest
                CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_canvas_action_base_revision_checksum
                CHECK (base_revision_checksum IS NULL
                    OR base_revision_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_canvas_action_status CHECK (status <> '')
        )"""
    )
    # ``canvas_events`` references this scoped key. Keep the repair outside
    # the CREATE TABLE statement so a pre-existing table from an interrupted
    # 0019 attempt receives the same parent key before its FK is created.
    _ensure_constraint(
        "uq_canvas_action_scope_id",
        "canvas_actions",
        "UNIQUE (workspace_id, project_id, id)",
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_canvas_actions_scope_created "
        "ON canvas_actions (workspace_id, project_id, canvas_id, created_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS canvas_events (
            id VARCHAR(64) PRIMARY KEY,
            canvas_id VARCHAR(64) NOT NULL,
            action_id VARCHAR(64),
            node_id VARCHAR(64),
            principal_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            sequence BIGINT NOT NULL,
            event_type VARCHAR(64) NOT NULL,
            payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_canvas_event_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_canvas_event_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_event_canvas FOREIGN KEY (canvas_id)
                REFERENCES canvases(id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_event_canvas_scope
                FOREIGN KEY (workspace_id, project_id, canvas_id)
                REFERENCES canvases(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_canvas_event_action_scope
                FOREIGN KEY (workspace_id, project_id, action_id)
                REFERENCES canvas_actions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT uq_canvas_event_sequence UNIQUE (canvas_id, sequence)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_canvas_events_canvas_sequence "
        "ON canvas_events (canvas_id, sequence)"
    )

    # Skill metadata is global to the Studio installation.  A definition's
    # latest pointer is the only mutable reference; each version is immutable
    # and content-addressed.
    op.execute(
        """CREATE TABLE IF NOT EXISTS skill_definitions (
            id VARCHAR(64) PRIMARY KEY,
            name VARCHAR(160) NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            source VARCHAR(120) NOT NULL,
            latest_version_id VARCHAR(64),
            enabled BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_skill_definition_name UNIQUE (name)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_skill_definitions_enabled_name "
        "ON skill_definitions (enabled, name)"
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS skill_versions (
            id VARCHAR(64) PRIMARY KEY,
            definition_id VARCHAR(64) NOT NULL,
            version INTEGER NOT NULL,
            content_sha256 VARCHAR(64) NOT NULL,
            frontmatter_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            body_text TEXT NOT NULL,
            resource_manifest_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT fk_skill_version_definition FOREIGN KEY (definition_id)
                REFERENCES skill_definitions(id) ON DELETE CASCADE,
            CONSTRAINT uq_skill_version_number UNIQUE (definition_id, version),
            CONSTRAINT uq_skill_version_content UNIQUE (definition_id, content_sha256),
            CONSTRAINT ck_skill_version_number CHECK (version >= 1),
            CONSTRAINT ck_skill_version_content_sha256
                CHECK (content_sha256 ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_skill_version_immutable CHECK (immutable = TRUE)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_skill_versions_definition_version "
        "ON skill_versions (definition_id, version)"
    )
    _ensure_constraint(
        "fk_skill_definition_latest_version",
        "skill_definitions",
        "FOREIGN KEY (latest_version_id) REFERENCES skill_versions(id) ON DELETE RESTRICT",
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Canvas workspace migration requires PostgreSQL 16")
    # A database containing Canvas Prompt jobs cannot be represented by the
    # 0018 discriminator.  Fail closed rather than silently relabelling an
    # immutable request during downgrade.
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM llm_prompt_generation_jobs
                WHERE media = 'canvas'
                   OR purpose IN ('canvas_plan','text','image','video','audio')
            ) THEN
                RAISE EXCEPTION 'cannot downgrade Canvas Prompt jobs to revision 0018';
            END IF;
        END $$"""
    )
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM execution_manifests
                WHERE executor_kind = 'remote_video'
            ) THEN
                RAISE EXCEPTION 'cannot downgrade remote_video manifests to revision 0018';
            END IF;
        END $$"""
    )
    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs")
    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind")
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_kind "
        "CHECK (executor_kind IN ('comfy','remote_image'))"
    )
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_refs "
        "CHECK ((executor_kind = 'comfy' AND workflow_definition_id IS NOT NULL AND workflow_version_id IS NOT NULL "
        "AND workflow_hash IS NOT NULL AND compiled_graph_hash IS NOT NULL AND compiler_version IS NOT NULL "
        "AND provider_id IS NULL AND model_id IS NULL) OR "
        "(executor_kind = 'remote_image' AND workflow_definition_id IS NULL AND workflow_version_id IS NULL "
        "AND workflow_hash IS NULL AND compiled_graph_hash IS NULL AND compiler_version IS NULL "
        "AND provider_id IS NOT NULL AND model_id IS NOT NULL))"
    )
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media_purpose")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_purpose")
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_purpose "
        "CHECK (purpose IN ('image_prompt','video_prompt','improve_prompt','h3_base','h3_reference'))"
    )
    # CASCADE handles the two cyclic pointer FKs and also removes indexes and
    # any partially-created dependent constraints from an interrupted upgrade.
    for table in _TABLES:
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
