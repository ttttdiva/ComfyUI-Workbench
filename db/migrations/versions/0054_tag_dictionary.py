"""Workspace Tag Dictionary for prompt autocomplete and related tags.

Prompt Library revisions remain the canonical store of user prompt parts; this
table only holds vocabulary (custom/imported tags and workspace overrides of
the packaged starter set).  No existing table is changed.
"""

from alembic import op

revision = "0054_tag_dictionary"
down_revision = "0053_merge_image_transform_tools"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Tag Dictionary migration requires PostgreSQL 16")
    op.execute(
        """CREATE TABLE tag_dictionary_entries (
        workspace_id VARCHAR(64) NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        name VARCHAR(160) NOT NULL,
        category VARCHAR(16) NOT NULL,
        aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
        ja_aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
        description TEXT NOT NULL DEFAULT '',
        related JSONB NOT NULL DEFAULT '[]'::jsonb,
        post_count BIGINT NOT NULL DEFAULT 0,
        favorite BOOLEAN NOT NULL DEFAULT false,
        source VARCHAR(16) NOT NULL,
        status VARCHAR(16) NOT NULL DEFAULT 'active',
        search_text TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (workspace_id, name),
        CONSTRAINT ck_tag_dictionary_category CHECK (category IN ('general','character','copyright','artist','meta','style','quality','rating','custom')),
        CONSTRAINT ck_tag_dictionary_source CHECK (source IN ('builtin','custom','imported')),
        CONSTRAINT ck_tag_dictionary_status CHECK (status IN ('active','deleted')),
        CONSTRAINT ck_tag_dictionary_post_count CHECK (post_count >= 0),
        CONSTRAINT ck_tag_dictionary_arrays CHECK (jsonb_typeof(aliases)='array' AND jsonb_typeof(ja_aliases)='array' AND jsonb_typeof(related)='array')
    )"""
    )
    op.execute(
        "CREATE INDEX ix_tag_dictionary_rank ON tag_dictionary_entries (workspace_id, status, favorite, post_count)"
    )
    op.execute(
        "CREATE INDEX ix_tag_dictionary_name_prefix ON tag_dictionary_entries (workspace_id, name text_pattern_ops)"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Tag Dictionary migration requires PostgreSQL 16")
    op.execute("DROP TABLE IF EXISTS tag_dictionary_entries")
