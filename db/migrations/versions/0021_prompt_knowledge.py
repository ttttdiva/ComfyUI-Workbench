"""Add server-owned Prompt Knowledge profiles and immutable guide revisions."""

from collections.abc import Sequence

from alembic import op

revision: str = "0021_prompt_knowledge"
down_revision: str | None = "0020_manga_plan_purpose"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Knowledge migration requires PostgreSQL 16")
    op.execute("""CREATE TABLE IF NOT EXISTS prompt_knowledge_profiles (
        id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64),
        label VARCHAR(160) NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        generic_only BOOLEAN NOT NULL DEFAULT FALSE,
        current_revision_id VARCHAR(64),
        immutable BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_prompt_knowledge_profiles_scope PRIMARY KEY (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_knowledge_profile_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_prompt_knowledge_profile_project FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
        CONSTRAINT ck_prompt_knowledge_profile_label CHECK (length(trim(label)) > 0)
    )""")
    op.execute("""CREATE TABLE IF NOT EXISTS prompt_knowledge_profile_revisions (
        id VARCHAR(64) NOT NULL,
        profile_id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64),
        revision INTEGER NOT NULL,
        parent_revision_id VARCHAR(64),
        label VARCHAR(160) NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        generic_only BOOLEAN NOT NULL DEFAULT FALSE,
        guide_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
        checksum VARCHAR(64) NOT NULL,
        immutable BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_prompt_knowledge_profile_revisions_scope PRIMARY KEY (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_knowledge_profile_revision_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_knowledge_profile_revision_number UNIQUE (workspace_id, project_id, profile_id, revision),
        CONSTRAINT fk_prompt_knowledge_profile_revision_profile FOREIGN KEY (workspace_id, project_id, profile_id) REFERENCES prompt_knowledge_profiles(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_prompt_knowledge_profile_revision_parent FOREIGN KEY (workspace_id, project_id, parent_revision_id) REFERENCES prompt_knowledge_profile_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT ck_prompt_knowledge_profile_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$'),
        CONSTRAINT ck_prompt_knowledge_profile_revision_number CHECK (revision >= 1)
    )""")
    op.execute("""CREATE TABLE IF NOT EXISTS prompt_guides (
        id VARCHAR(64) NOT NULL,
        profile_id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64),
        model_id VARCHAR(128),
        generic_only BOOLEAN NOT NULL DEFAULT FALSE,
        current_revision_id VARCHAR(64),
        immutable BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_prompt_guides_scope PRIMARY KEY (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_guide_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT fk_prompt_guide_profile FOREIGN KEY (workspace_id, project_id, profile_id) REFERENCES prompt_knowledge_profiles(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT ck_prompt_guide_target CHECK ((generic_only = TRUE AND model_id IS NULL) OR (generic_only = FALSE AND model_id IS NOT NULL))
    )""")
    op.execute("""CREATE TABLE IF NOT EXISTS prompt_guide_revisions (
        id VARCHAR(64) NOT NULL,
        guide_id VARCHAR(64) NOT NULL,
        profile_id VARCHAR(64) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64),
        revision INTEGER NOT NULL,
        parent_revision_id VARCHAR(64),
        model_id VARCHAR(128),
        generic_only BOOLEAN NOT NULL DEFAULT FALSE,
        content TEXT NOT NULL,
        checksum VARCHAR(64) NOT NULL,
        provenance_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        immutable BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        CONSTRAINT pk_prompt_guide_revisions_scope PRIMARY KEY (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_guide_revision_scope_id UNIQUE (workspace_id, project_id, id),
        CONSTRAINT uq_prompt_guide_revision_number UNIQUE (workspace_id, project_id, guide_id, revision),
        CONSTRAINT fk_prompt_guide_revision_guide FOREIGN KEY (workspace_id, project_id, guide_id) REFERENCES prompt_guides(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_prompt_guide_revision_profile FOREIGN KEY (workspace_id, project_id, profile_id) REFERENCES prompt_knowledge_profiles(workspace_id, project_id, id) ON DELETE CASCADE,
        CONSTRAINT fk_prompt_guide_revision_parent FOREIGN KEY (workspace_id, project_id, parent_revision_id) REFERENCES prompt_guide_revisions(workspace_id, project_id, id) ON DELETE RESTRICT,
        CONSTRAINT ck_prompt_guide_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$'),
        CONSTRAINT ck_prompt_guide_revision_content CHECK (length(trim(content)) > 0),
        CONSTRAINT ck_prompt_guide_revision_number CHECK (revision >= 1),
        CONSTRAINT ck_prompt_guide_revision_target CHECK ((generic_only = TRUE AND model_id IS NULL) OR (generic_only = FALSE AND model_id IS NOT NULL))
    )""")
    op.execute("ALTER TABLE llm_prompt_generation_jobs ADD COLUMN IF NOT EXISTS knowledge_profile_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_generation_jobs ADD COLUMN IF NOT EXISTS guide_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_generation_jobs ADD COLUMN IF NOT EXISTS guide_revision_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_generation_jobs ADD COLUMN IF NOT EXISTS guide_checksum VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_generation_jobs ADD COLUMN IF NOT EXISTS guide_provenance_json JSONB")
    op.execute("ALTER TABLE llm_prompt_revisions ADD COLUMN IF NOT EXISTS knowledge_profile_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_revisions ADD COLUMN IF NOT EXISTS guide_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_revisions ADD COLUMN IF NOT EXISTS guide_revision_id VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_revisions ADD COLUMN IF NOT EXISTS guide_checksum VARCHAR(64)")
    op.execute("ALTER TABLE llm_prompt_revisions ADD COLUMN IF NOT EXISTS guide_provenance_json JSONB")
    op.execute("CREATE INDEX IF NOT EXISTS ix_prompt_knowledge_profiles_scope_label ON prompt_knowledge_profiles(workspace_id, project_id, label)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_prompt_guides_scope_profile_model ON prompt_guides(workspace_id, project_id, profile_id, model_id)")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Knowledge migration requires PostgreSQL 16")
    for table in ("prompt_guide_revisions", "prompt_guides", "prompt_knowledge_profile_revisions", "prompt_knowledge_profiles"):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
    for column in ("guide_provenance_json", "guide_checksum", "guide_revision_id", "guide_id", "knowledge_profile_id"):
        op.execute(f"ALTER TABLE llm_prompt_generation_jobs DROP COLUMN IF EXISTS {column}")
        op.execute(f"ALTER TABLE llm_prompt_revisions DROP COLUMN IF EXISTS {column}")
