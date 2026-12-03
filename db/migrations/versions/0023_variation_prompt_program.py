"""Add generic Prompt Component / Program / Schema persistence for Variation V2.

The V2 tables are additive.  Variation V1 candidate, preview, combination and
run-binding rows remain in place and keep their existing shape; the two
surfaces share ``variation_previews`` and ``variation_combinations`` through
nullable, schema-versioned columns.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0023_variation_prompt_program"
down_revision: str | None = "0022_variation_generator"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Variation Prompt Program migration requires PostgreSQL 16")


def _add_constraint(sql: str) -> None:
    """Add a named constraint when it is not already present.

    Alembic's ``IF NOT EXISTS`` is not available for constraints.  The small
    DO block keeps a retry after a partially applied migration idempotent while
    still surfacing real SQL errors.
    """

    op.execute(
        "DO $$ BEGIN "
        f"{sql}; "
        "EXCEPTION WHEN duplicate_object THEN NULL; END $$"
    )


def upgrade() -> None:
    _require_postgres()

    # Component stable identity and immutable revision.  The latest pointer is
    # added after both tables exist so a create + first revision can be committed
    # atomically with a deferred FK.
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_components (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            component_kind VARCHAR(16) NOT NULL,
            role_id VARCHAR(64),
            namespace_path VARCHAR(512) NOT NULL,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            latest_revision_id VARCHAR(64) NOT NULL,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_components PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_component_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_variation_prompt_component_namespace UNIQUE (workspace_id, project_id, namespace_path),
            CONSTRAINT fk_variation_prompt_component_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_component_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_component_kind CHECK (component_kind IN ('selectable','fragment')),
            CONSTRAINT ck_variation_prompt_component_role CHECK (
                (component_kind = 'selectable' AND role_id IS NOT NULL)
                OR (component_kind = 'fragment' AND role_id IS NULL)
            ),
            CONSTRAINT ck_variation_prompt_component_namespace CHECK (
                namespace_path ~ '^[a-z0-9][a-z0-9_.-]*(/[a-z0-9][a-z0-9_.-]*)*$'
                AND length(namespace_path) <= 512
                AND namespace_path NOT LIKE '%//%'
            ),
            CONSTRAINT ck_variation_prompt_component_status CHECK (status IN ('active','archived'))
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_component_revisions (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            component_id VARCHAR(64) NOT NULL,
            revision INTEGER NOT NULL,
            label VARCHAR(160) NOT NULL,
            template_source TEXT NOT NULL DEFAULT '',
            default_category VARCHAR(80),
            positive_segments_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            positive_segments_ast_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            negative_template_source TEXT NOT NULL DEFAULT '',
            negative_template_ast_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            parameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            exports_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            compatibility_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            base_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
            quality_score DOUBLE PRECISION NOT NULL DEFAULT 0.5,
            checksum VARCHAR(64) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_component_revisions PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_component_revision_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_variation_prompt_component_revision_number UNIQUE
                (workspace_id, project_id, component_id, revision),
            CONSTRAINT fk_variation_prompt_component_revision_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_component_revision_component FOREIGN KEY
                (workspace_id, project_id, component_id)
                REFERENCES variation_prompt_components(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_component_revision_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_component_revision_number CHECK (revision >= 1),
            CONSTRAINT ck_variation_prompt_component_revision_label CHECK (length(trim(label)) > 0),
            CONSTRAINT ck_variation_prompt_component_revision_weight CHECK
                (base_weight > 0 AND base_weight <= 1000000),
            CONSTRAINT ck_variation_prompt_component_revision_quality CHECK
                (quality_score >= 0 AND quality_score <= 1),
            CONSTRAINT ck_variation_prompt_component_revision_immutable CHECK (immutable = TRUE),
            CONSTRAINT ck_variation_prompt_component_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$')
        )"""
    )
    _add_constraint(
        "ALTER TABLE variation_prompt_components ADD CONSTRAINT "
        "fk_variation_prompt_component_latest_revision_scope FOREIGN KEY "
        "(workspace_id, project_id, latest_revision_id) REFERENCES "
        "variation_prompt_component_revisions(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_components_scope_role_status_namespace "
        "ON variation_prompt_components(workspace_id, project_id, role_id, status, namespace_path)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_component_revisions_scope_component_revision "
        "ON variation_prompt_component_revisions(workspace_id, project_id, component_id, revision)"
    )

    # Prompt Programs and Prompt Schemas follow the same stable/revision
    # pattern.  Definitions are JSON snapshots so adding a role or stage is a
    # data operation, not a Python enum/migration change.
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_programs (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            label VARCHAR(160) NOT NULL,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            latest_revision_id VARCHAR(64) NOT NULL,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_programs PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_program_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT fk_variation_prompt_program_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_program_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_program_label CHECK (length(trim(label)) > 0),
            CONSTRAINT ck_variation_prompt_program_status CHECK (status IN ('active','archived'))
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_program_revisions (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            program_id VARCHAR(64) NOT NULL,
            revision INTEGER NOT NULL,
            definition_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            checksum VARCHAR(64) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_program_revisions PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_program_revision_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_variation_prompt_program_revision_number UNIQUE
                (workspace_id, project_id, program_id, revision),
            CONSTRAINT fk_variation_prompt_program_revision_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_program_revision_program FOREIGN KEY
                (workspace_id, project_id, program_id)
                REFERENCES variation_prompt_programs(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_program_revision_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_program_revision_number CHECK (revision >= 1),
            CONSTRAINT ck_variation_prompt_program_revision_definition CHECK
                (jsonb_typeof(definition_json) = 'object'),
            CONSTRAINT ck_variation_prompt_program_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_variation_prompt_program_revision_immutable CHECK (immutable = TRUE)
        )"""
    )
    _add_constraint(
        "ALTER TABLE variation_prompt_programs ADD CONSTRAINT "
        "fk_variation_prompt_program_latest_revision_scope FOREIGN KEY "
        "(workspace_id, project_id, latest_revision_id) REFERENCES "
        "variation_prompt_program_revisions(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_programs_scope_status_created "
        "ON variation_prompt_programs(workspace_id, project_id, status, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_program_revisions_scope_program_revision "
        "ON variation_prompt_program_revisions(workspace_id, project_id, program_id, revision)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_schemas (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            label VARCHAR(160) NOT NULL,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            latest_revision_id VARCHAR(64) NOT NULL,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_schemas PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_schema_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT fk_variation_prompt_schema_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_schema_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_schema_label CHECK (length(trim(label)) > 0),
            CONSTRAINT ck_variation_prompt_schema_status CHECK (status IN ('active','archived'))
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_prompt_schema_revisions (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            schema_id VARCHAR(64) NOT NULL,
            revision INTEGER NOT NULL,
            definition_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            checksum VARCHAR(64) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_prompt_schema_revisions PRIMARY KEY (id),
            CONSTRAINT uq_variation_prompt_schema_revision_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_variation_prompt_schema_revision_number UNIQUE
                (workspace_id, project_id, schema_id, revision),
            CONSTRAINT fk_variation_prompt_schema_revision_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_schema_revision_schema FOREIGN KEY
                (workspace_id, project_id, schema_id)
                REFERENCES variation_prompt_schemas(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_prompt_schema_revision_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_prompt_schema_revision_number CHECK (revision >= 1),
            CONSTRAINT ck_variation_prompt_schema_revision_definition CHECK
                (jsonb_typeof(definition_json) = 'object'),
            CONSTRAINT ck_variation_prompt_schema_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_variation_prompt_schema_revision_immutable CHECK (immutable = TRUE)
        )"""
    )
    _add_constraint(
        "ALTER TABLE variation_prompt_schemas ADD CONSTRAINT "
        "fk_variation_prompt_schema_latest_revision_scope FOREIGN KEY "
        "(workspace_id, project_id, latest_revision_id) REFERENCES "
        "variation_prompt_schema_revisions(workspace_id, project_id, id) "
        "ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_schemas_scope_status_created "
        "ON variation_prompt_schemas(workspace_id, project_id, status, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_prompt_schema_revisions_scope_schema_revision "
        "ON variation_prompt_schema_revisions(workspace_id, project_id, schema_id, revision)"
    )

    # V1 rows receive schema_version 1.0 and NULL V2 pins.  V2 rows must pin
    # both immutable revisions plus the compiler version.
    op.execute(
        "ALTER TABLE variation_previews "
        "ADD COLUMN IF NOT EXISTS schema_version VARCHAR(8) NOT NULL DEFAULT '1.0'"
    )
    op.execute("ALTER TABLE variation_previews ADD COLUMN IF NOT EXISTS prompt_program_revision_id VARCHAR(64)")
    op.execute("ALTER TABLE variation_previews ADD COLUMN IF NOT EXISTS prompt_schema_revision_id VARCHAR(64)")
    op.execute("ALTER TABLE variation_previews ADD COLUMN IF NOT EXISTS compiler_version VARCHAR(64)")
    _add_constraint(
        "ALTER TABLE variation_previews ADD CONSTRAINT ck_variation_preview_schema_version_v2 "
        "CHECK (schema_version IN ('1.0','2.0'))"
    )
    _add_constraint(
        "ALTER TABLE variation_previews ADD CONSTRAINT ck_variation_preview_schema_pin_v2 "
        "CHECK ((schema_version = '1.0' AND prompt_program_revision_id IS NULL "
        "AND prompt_schema_revision_id IS NULL AND compiler_version IS NULL) "
        "OR (schema_version = '2.0' AND prompt_program_revision_id IS NOT NULL "
        "AND prompt_schema_revision_id IS NOT NULL AND compiler_version IS NOT NULL))"
    )
    _add_constraint(
        "ALTER TABLE variation_previews ADD CONSTRAINT fk_variation_preview_program_revision_scope "
        "FOREIGN KEY (workspace_id, project_id, prompt_program_revision_id) REFERENCES "
        "variation_prompt_program_revisions(workspace_id, project_id, id) ON DELETE RESTRICT"
    )
    _add_constraint(
        "ALTER TABLE variation_previews ADD CONSTRAINT fk_variation_preview_schema_revision_scope "
        "FOREIGN KEY (workspace_id, project_id, prompt_schema_revision_id) REFERENCES "
        "variation_prompt_schema_revisions(workspace_id, project_id, id) ON DELETE RESTRICT"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_previews_scope_schema_program_created "
        "ON variation_previews(workspace_id, project_id, schema_version, prompt_program_revision_id, created_at DESC)"
    )

    op.execute("ALTER TABLE variation_combinations ADD COLUMN IF NOT EXISTS party_size SMALLINT")
    op.execute("ALTER TABLE variation_combinations ADD COLUMN IF NOT EXISTS pose_frame_index SMALLINT")
    op.execute("ALTER TABLE variation_combinations ADD COLUMN IF NOT EXISTS compiled_plan_json JSONB")
    op.execute("ALTER TABLE variation_combinations ADD COLUMN IF NOT EXISTS compiled_plan_checksum VARCHAR(64)")
    _add_constraint(
        "ALTER TABLE variation_combinations ADD CONSTRAINT ck_variation_combination_v2_plan "
        "CHECK ((party_size IS NULL AND compiled_plan_json IS NULL AND compiled_plan_checksum IS NULL) "
        "OR (party_size BETWEEN 1 AND 8 AND jsonb_typeof(compiled_plan_json) = 'object' "
        "AND compiled_plan_checksum ~ '^[a-f0-9]{64}$'))"
    )
    _add_constraint(
        "ALTER TABLE variation_combinations ADD CONSTRAINT ck_variation_combination_v2_pose_frame "
        "CHECK (pose_frame_index IS NULL OR pose_frame_index >= 0)"
    )

    # Preview pool snapshot and selected member snapshot.  A scoped FK is used
    # for every cross-tenant reference; opaque IDs alone never join projects.
    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_preview_component_snapshots (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            preview_id VARCHAR(64) NOT NULL,
            stage_id VARCHAR(64) NOT NULL,
            role_id VARCHAR(64) NOT NULL,
            scope_kind VARCHAR(16) NOT NULL,
            slot_index SMALLINT NOT NULL,
            component_id VARCHAR(64) NOT NULL,
            component_revision_id VARCHAR(64) NOT NULL,
            component_checksum VARCHAR(64) NOT NULL,
            namespace_path VARCHAR(512) NOT NULL,
            base_effective_weight DOUBLE PRECISION NOT NULL,
            score_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_preview_component_snapshots PRIMARY KEY
                (preview_id, stage_id, slot_index, component_id),
            CONSTRAINT uq_variation_preview_component_snapshot_key UNIQUE
                (preview_id, stage_id, slot_index, component_id),
            CONSTRAINT fk_variation_preview_component_snapshot_project FOREIGN KEY
                (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_preview_component_snapshot_preview FOREIGN KEY
                (workspace_id, project_id, preview_id) REFERENCES variation_previews(workspace_id, project_id, id)
                ON DELETE CASCADE,
            CONSTRAINT fk_variation_preview_component_snapshot_component FOREIGN KEY
                (workspace_id, project_id, component_id) REFERENCES variation_prompt_components(workspace_id, project_id, id)
                ON DELETE RESTRICT,
            CONSTRAINT fk_variation_preview_component_snapshot_revision FOREIGN KEY
                (workspace_id, project_id, component_revision_id)
                REFERENCES variation_prompt_component_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_preview_component_snapshot_scope CHECK
                ((scope_kind = 'scene' AND slot_index = -1) OR
                 (scope_kind = 'slot' AND slot_index BETWEEN 0 AND 7)),
            CONSTRAINT ck_variation_preview_component_snapshot_checksum CHECK
                (component_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_variation_preview_component_snapshot_weight CHECK
                (base_effective_weight > 0 AND base_effective_weight <= 1000000000)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_preview_component_snapshots_scope_component_created "
        "ON variation_preview_component_snapshots(workspace_id, project_id, component_id, created_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_combination_component_members (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            combination_id VARCHAR(64) NOT NULL,
            stage_id VARCHAR(64) NOT NULL,
            role_id VARCHAR(64) NOT NULL,
            scope_kind VARCHAR(16) NOT NULL,
            slot_index SMALLINT NOT NULL,
            component_id VARCHAR(64) NOT NULL,
            component_revision_id VARCHAR(64) NOT NULL,
            component_checksum VARCHAR(64) NOT NULL,
            namespace_path_snapshot VARCHAR(512) NOT NULL,
            label_snapshot VARCHAR(160) NOT NULL,
            selection_mode VARCHAR(16) NOT NULL,
            score_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_combination_component_members PRIMARY KEY
                (combination_id, stage_id, slot_index),
            CONSTRAINT fk_variation_combination_component_member_project FOREIGN KEY
                (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_combination_component_member_combination FOREIGN KEY
                (workspace_id, project_id, combination_id) REFERENCES variation_combinations(workspace_id, project_id, id)
                ON DELETE CASCADE,
            CONSTRAINT fk_variation_combination_component_member_component FOREIGN KEY
                (workspace_id, project_id, component_id) REFERENCES variation_prompt_components(workspace_id, project_id, id)
                ON DELETE RESTRICT,
            CONSTRAINT fk_variation_combination_component_member_revision FOREIGN KEY
                (workspace_id, project_id, component_revision_id)
                REFERENCES variation_prompt_component_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_combination_component_member_scope CHECK
                ((scope_kind = 'scene' AND slot_index = -1) OR
                 (scope_kind = 'slot' AND slot_index BETWEEN 0 AND 7)),
            CONSTRAINT ck_variation_combination_component_member_checksum CHECK
                (component_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_variation_combination_component_member_mode CHECK
                (selection_mode IN ('random','fixed'))
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_combination_component_members_scope_component_created "
        "ON variation_combination_component_members(workspace_id, project_id, component_id, created_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_preview_fragment_revisions (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            preview_id VARCHAR(64) NOT NULL,
            namespace_path VARCHAR(512) NOT NULL,
            component_id VARCHAR(64) NOT NULL,
            component_revision_id VARCHAR(64) NOT NULL,
            component_checksum VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_preview_fragment_revisions PRIMARY KEY (preview_id, namespace_path),
            CONSTRAINT uq_variation_preview_fragment_revision_path UNIQUE (preview_id, namespace_path),
            CONSTRAINT fk_variation_preview_fragment_revision_project FOREIGN KEY
                (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_preview_fragment_revision_preview FOREIGN KEY
                (workspace_id, project_id, preview_id) REFERENCES variation_previews(workspace_id, project_id, id)
                ON DELETE CASCADE,
            CONSTRAINT fk_variation_preview_fragment_revision_component FOREIGN KEY
                (workspace_id, project_id, component_id) REFERENCES variation_prompt_components(workspace_id, project_id, id)
                ON DELETE RESTRICT,
            CONSTRAINT fk_variation_preview_fragment_revision_revision FOREIGN KEY
                (workspace_id, project_id, component_revision_id)
                REFERENCES variation_prompt_component_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT ck_variation_preview_fragment_revision_checksum CHECK
                (component_checksum ~ '^[a-f0-9]{64}$')
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_preview_fragment_revisions_scope_component_created "
        "ON variation_preview_fragment_revisions(workspace_id, project_id, component_id, created_at)"
    )

    op.execute(
        """CREATE TABLE IF NOT EXISTS variation_import_receipts (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL,
            source_kind VARCHAR(32) NOT NULL,
            source_digest VARCHAR(64) NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            summary_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            applied BOOLEAN NOT NULL DEFAULT FALSE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_variation_import_receipts PRIMARY KEY (id),
            CONSTRAINT uq_variation_import_receipt_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT fk_variation_import_receipt_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_variation_import_receipt_principal FOREIGN KEY (principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT uq_variation_import_receipt_idempotency UNIQUE
                (principal_id, workspace_id, project_id, idempotency_key),
            CONSTRAINT ck_variation_import_receipt_source_kind CHECK (length(trim(source_kind)) > 0),
            CONSTRAINT ck_variation_import_receipt_digest CHECK (source_digest ~ '^[a-f0-9]{64}$')
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_variation_import_receipts_principal_scope_created "
        "ON variation_import_receipts(principal_id, workspace_id, project_id, created_at DESC)"
    )


def downgrade() -> None:
    _require_postgres()

    # Never silently erase a V2 immutable preview.  V1 rows (schema_version
    # 1.0, nullable V2 columns) are intentionally allowed to remain while the
    # additive migration is removed.
    op.execute(
        """DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM variation_previews WHERE schema_version = '2.0')
               OR EXISTS (
                   SELECT 1 FROM variation_combinations
                   WHERE compiled_plan_checksum IS NOT NULL
               ) THEN
                RAISE EXCEPTION 'cannot downgrade variation prompt program while V2 previews exist';
            END IF;
        END $$"""
    )

    # Drop V2 children first, then nullable columns/FKs on the V1 tables.
    for table in (
        "variation_import_receipts",
        "variation_preview_fragment_revisions",
        "variation_combination_component_members",
        "variation_preview_component_snapshots",
    ):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')

    for constraint in (
        "fk_variation_preview_program_revision_scope",
        "fk_variation_preview_schema_revision_scope",
        "ck_variation_preview_schema_pin_v2",
        "ck_variation_preview_schema_version_v2",
    ):
        op.execute(f"ALTER TABLE variation_previews DROP CONSTRAINT IF EXISTS {constraint}")
    op.execute(
        "ALTER TABLE variation_previews "
        "DROP COLUMN IF EXISTS compiler_version, "
        "DROP COLUMN IF EXISTS prompt_schema_revision_id, "
        "DROP COLUMN IF EXISTS prompt_program_revision_id, "
        "DROP COLUMN IF EXISTS schema_version"
    )
    for constraint in (
        "ck_variation_combination_v2_pose_frame",
        "ck_variation_combination_v2_plan",
    ):
        op.execute(f"ALTER TABLE variation_combinations DROP CONSTRAINT IF EXISTS {constraint}")
    op.execute(
        "ALTER TABLE variation_combinations "
        "DROP COLUMN IF EXISTS compiled_plan_checksum, "
        "DROP COLUMN IF EXISTS compiled_plan_json, "
        "DROP COLUMN IF EXISTS pose_frame_index, "
        "DROP COLUMN IF EXISTS party_size"
    )

    # Stable latest pointers are the only cycles.  Remove them before dropping
    # revision tables; V1 tables are untouched.
    op.execute("ALTER TABLE variation_prompt_components DROP CONSTRAINT IF EXISTS fk_variation_prompt_component_latest_revision_scope")
    op.execute("ALTER TABLE variation_prompt_programs DROP CONSTRAINT IF EXISTS fk_variation_prompt_program_latest_revision_scope")
    op.execute("ALTER TABLE variation_prompt_schemas DROP CONSTRAINT IF EXISTS fk_variation_prompt_schema_latest_revision_scope")
    for table in (
        "variation_prompt_component_revisions",
        "variation_prompt_components",
        "variation_prompt_program_revisions",
        "variation_prompt_programs",
        "variation_prompt_schema_revisions",
        "variation_prompt_schemas",
    ):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
