"""Add durable PostgreSQL Variation Generator snapshots and run bindings."""

from collections.abc import Sequence

from alembic import op


revision: str = "0022_variation_generator"
down_revision: str | None = "0021_prompt_knowledge"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Variation Generator migration requires PostgreSQL 16")

    # Candidate identity and append-only revisions are created separately so
    # the candidate's non-null latest_revision pointer can be added after both
    # tables exist.  It is deferred to permit the initial identity + revision
    # pair to be committed as one transaction.
    op.execute("""CREATE TABLE IF NOT EXISTS variation_candidates (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        axis VARCHAR(24) NOT NULL,
        status VARCHAR(16) NOT NULL DEFAULT 'active',
        latest_revision_id VARCHAR(64) NOT NULL,
        created_by_principal_id VARCHAR(64) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_candidates PRIMARY KEY (id),
        CONSTRAINT uq_variation_candidate_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_variation_candidate_project FOREIGN KEY (workspace_id, project_id)
            REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_candidate_principal FOREIGN KEY (created_by_principal_id)
            REFERENCES principals(id) ON DELETE RESTRICT,
        CONSTRAINT ck_variation_candidate_axis CHECK (axis IN ('outfit','pose','expression','background','camera','lighting')),
        CONSTRAINT ck_variation_candidate_status CHECK (status IN ('active','archived'))
    )""")
    op.execute("""CREATE TABLE IF NOT EXISTS variation_candidate_revisions (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        candidate_id VARCHAR(64) NOT NULL,
        revision INTEGER NOT NULL,
        label VARCHAR(160) NOT NULL,
        positive_prompt TEXT NOT NULL DEFAULT '',
        negative_prompt TEXT NOT NULL DEFAULT '',
        tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        requires_tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        excludes_tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        base_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
        quality_score DOUBLE PRECISION NOT NULL DEFAULT 0.5,
        checksum VARCHAR(64) NOT NULL,
        immutable BOOLEAN NOT NULL DEFAULT TRUE,
        created_by_principal_id VARCHAR(64) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_candidate_revisions PRIMARY KEY (id),
        CONSTRAINT uq_variation_candidate_revision_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT uq_variation_candidate_revision_number UNIQUE (workspace_id, project_id, candidate_id, revision),
        CONSTRAINT fk_variation_candidate_revision_project FOREIGN KEY (workspace_id, project_id)
            REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_candidate_revision_candidate FOREIGN KEY (workspace_id, project_id, candidate_id)
            REFERENCES variation_candidates(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_candidate_revision_principal FOREIGN KEY (created_by_principal_id)
            REFERENCES principals(id) ON DELETE RESTRICT,
        CONSTRAINT ck_variation_candidate_revision_number CHECK (revision >= 1),
        CONSTRAINT ck_variation_candidate_revision_label CHECK (length(trim(label)) > 0),
        CONSTRAINT ck_variation_candidate_revision_weight CHECK (base_weight > 0 AND base_weight <= 1000000),
        CONSTRAINT ck_variation_candidate_revision_quality CHECK (quality_score >= 0 AND quality_score <= 1),
        CONSTRAINT ck_variation_candidate_revision_immutable CHECK (immutable = TRUE),
        CONSTRAINT ck_variation_candidate_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$')
    )""")
    op.execute("""DO $$ BEGIN
        ALTER TABLE variation_candidates
            ADD CONSTRAINT fk_variation_candidate_latest_revision_scope
            FOREIGN KEY (workspace_id, project_id, latest_revision_id)
            REFERENCES variation_candidate_revisions(workspace_id, project_id, id)
            ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED;
    EXCEPTION WHEN duplicate_object THEN NULL; END $$""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_candidates_scope_axis_status_created ON variation_candidates(workspace_id, project_id, axis, status, created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_candidate_revisions_scope_candidate_revision ON variation_candidate_revisions(workspace_id, project_id, candidate_id, revision)")

    op.execute("""CREATE TABLE IF NOT EXISTS variation_previews (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL,
        parent_preview_id VARCHAR(64),
        source_combination_id VARCHAR(64),
        request_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        canonical_image_request_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        request_digest VARCHAR(64) NOT NULL,
        master_seed BIGINT NOT NULL,
        requested_count INTEGER NOT NULL,
        scoring_version VARCHAR(8) NOT NULL DEFAULT '1.0',
        scoring_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        idempotency_key VARCHAR(256) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_previews PRIMARY KEY (id),
        CONSTRAINT uq_variation_preview_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_variation_preview_project FOREIGN KEY (workspace_id, project_id)
            REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_preview_principal FOREIGN KEY (principal_id)
            REFERENCES principals(id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_preview_parent_scope FOREIGN KEY (workspace_id, project_id, parent_preview_id)
            REFERENCES variation_previews(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT uq_variation_preview_idempotency UNIQUE (principal_id, workspace_id, project_id, idempotency_key),
        CONSTRAINT ck_variation_preview_digest CHECK (request_digest ~ '^[a-f0-9]{64}$'),
        CONSTRAINT ck_variation_preview_seed CHECK (master_seed >= 0 AND master_seed <= 9223372036854775807),
        CONSTRAINT ck_variation_preview_count CHECK (requested_count >= 1 AND requested_count <= 64),
        CONSTRAINT ck_variation_preview_scoring_version CHECK (scoring_version = '1.0')
    )""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_previews_principal_scope_created ON variation_previews(principal_id, workspace_id, project_id, created_at DESC)")

    op.execute("""CREATE TABLE IF NOT EXISTS variation_preview_candidates (
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        preview_id VARCHAR(64) NOT NULL,
        axis VARCHAR(24) NOT NULL,
        candidate_id VARCHAR(64) NOT NULL,
        candidate_revision_id VARCHAR(64) NOT NULL,
        candidate_checksum VARCHAR(64) NOT NULL,
        base_effective_weight DOUBLE PRECISION NOT NULL,
        stats_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_preview_candidates PRIMARY KEY (preview_id, candidate_revision_id),
        CONSTRAINT fk_variation_preview_candidate_preview_scope FOREIGN KEY (workspace_id, project_id, preview_id)
            REFERENCES variation_previews(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_preview_candidate_revision_scope FOREIGN KEY (workspace_id, project_id, candidate_revision_id)
            REFERENCES variation_candidate_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT fk_variation_preview_candidate_candidate_scope FOREIGN KEY (workspace_id, project_id, candidate_id)
            REFERENCES variation_candidates(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT uq_variation_preview_candidate_axis_candidate UNIQUE (preview_id, axis, candidate_id),
        CONSTRAINT ck_variation_preview_candidate_axis CHECK (axis IN ('outfit','pose','expression','background','camera','lighting')),
        CONSTRAINT ck_variation_preview_candidate_weight CHECK (base_effective_weight > 0 AND base_effective_weight <= 1000000000),
        CONSTRAINT ck_variation_preview_candidate_checksum CHECK (candidate_checksum ~ '^[a-f0-9]{64}$')
    )""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_preview_candidates_scope_candidate_created ON variation_preview_candidates(workspace_id, project_id, candidate_id, created_at)")

    op.execute("""CREATE TABLE IF NOT EXISTS variation_combinations (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        preview_id VARCHAR(64) NOT NULL,
        ordinal INTEGER NOT NULL,
        positive_prompt TEXT NOT NULL,
        negative_prompt TEXT NOT NULL DEFAULT '',
        sample_seed BIGINT NOT NULL,
        combination_checksum VARCHAR(64) NOT NULL,
        score_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_combinations PRIMARY KEY (id),
        CONSTRAINT uq_variation_combination_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_variation_combination_preview_scope FOREIGN KEY (workspace_id, project_id, preview_id)
            REFERENCES variation_previews(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT uq_variation_combination_ordinal UNIQUE (preview_id, ordinal),
        CONSTRAINT uq_variation_combination_checksum UNIQUE (preview_id, combination_checksum),
        CONSTRAINT ck_variation_combination_ordinal CHECK (ordinal >= 0),
        CONSTRAINT ck_variation_combination_seed CHECK (sample_seed >= 0 AND sample_seed <= 9223372036854775807),
        CONSTRAINT ck_variation_combination_checksum CHECK (combination_checksum ~ '^[a-f0-9]{64}$')
    )""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_combinations_preview_ordinal ON variation_combinations(preview_id, ordinal)")
    op.execute("""DO $$ BEGIN
        ALTER TABLE variation_previews
            ADD CONSTRAINT fk_variation_preview_source_combination_scope
            FOREIGN KEY (workspace_id, project_id, source_combination_id)
            REFERENCES variation_combinations(workspace_id, project_id, id)
            ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED;
    EXCEPTION WHEN duplicate_object THEN NULL; END $$""")

    op.execute("""CREATE TABLE IF NOT EXISTS variation_combination_members (
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        combination_id VARCHAR(64) NOT NULL,
        axis VARCHAR(24) NOT NULL,
        candidate_id VARCHAR(64) NOT NULL,
        candidate_revision_id VARCHAR(64) NOT NULL,
        candidate_checksum VARCHAR(64) NOT NULL,
        label_snapshot VARCHAR(160) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_combination_members PRIMARY KEY (combination_id, axis),
        CONSTRAINT fk_variation_combination_member_combination_scope FOREIGN KEY (workspace_id, project_id, combination_id)
            REFERENCES variation_combinations(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_combination_member_revision_scope FOREIGN KEY (workspace_id, project_id, candidate_revision_id)
            REFERENCES variation_candidate_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT fk_variation_combination_member_candidate_scope FOREIGN KEY (workspace_id, project_id, candidate_id)
            REFERENCES variation_candidates(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT ck_variation_combination_member_axis CHECK (axis IN ('outfit','pose','expression','background','camera','lighting')),
        CONSTRAINT ck_variation_combination_member_checksum CHECK (candidate_checksum ~ '^[a-f0-9]{64}$')
    )""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_combination_members_scope_candidate_created ON variation_combination_members(workspace_id, project_id, candidate_id, created_at)")

    op.execute("""CREATE TABLE IF NOT EXISTS variation_run_bindings (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL,
        preview_id VARCHAR(64) NOT NULL,
        combination_id VARCHAR(64) NOT NULL,
        run_id VARCHAR(64) NOT NULL,
        operation_idempotency_key VARCHAR(256) NOT NULL,
        derived_run_idempotency_key VARCHAR(256) NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_variation_run_bindings PRIMARY KEY (id),
        CONSTRAINT uq_variation_binding_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_variation_binding_project FOREIGN KEY (workspace_id, project_id)
            REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_binding_principal FOREIGN KEY (principal_id)
            REFERENCES principals(id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_binding_preview_scope FOREIGN KEY (workspace_id, project_id, preview_id)
            REFERENCES variation_previews(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_variation_binding_combination_scope FOREIGN KEY (workspace_id, project_id, combination_id)
            REFERENCES variation_combinations(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT fk_variation_binding_run_scope FOREIGN KEY (workspace_id, project_id, run_id)
            REFERENCES runs(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT uq_variation_binding_operation_combination UNIQUE
            (principal_id, workspace_id, project_id, operation_idempotency_key, combination_id),
        CONSTRAINT uq_variation_binding_run_scope UNIQUE (workspace_id, project_id, run_id)
    )""")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_bindings_principal_scope_created ON variation_run_bindings(principal_id, workspace_id, project_id, created_at DESC)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_variation_bindings_scope_combination ON variation_run_bindings(workspace_id, project_id, combination_id)")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Variation Generator migration requires PostgreSQL 16")
    # Drop children first; the latest revision pointer is then removed before
    # dropping the two cyclic candidate tables.
    for table in (
        "variation_run_bindings",
        "variation_combination_members",
        "variation_combinations",
        "variation_preview_candidates",
        "variation_previews",
    ):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
    op.execute("ALTER TABLE variation_candidates DROP CONSTRAINT IF EXISTS fk_variation_candidate_latest_revision_scope")
    op.execute('DROP TABLE IF EXISTS "variation_candidate_revisions" CASCADE')
    op.execute('DROP TABLE IF EXISTS "variation_candidates" CASCADE')
