"""共有キャラクターの不変snapshotと採用・リンクを保存する。"""
from alembic import op

revision = "0075_shared_character_consumer"
down_revision = "0074_runs_creation_artifact_indexes"
branch_labels = None
depends_on = None


def upgrade():
    op.execute('''CREATE TABLE shared_character_snapshots (
        workspace_id varchar(64) NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        connection_id varchar(64) NOT NULL, base_url text NOT NULL, owner_user_id varchar(200) NOT NULL,
        shared_id varchar(36) NOT NULL, revision_id varchar(36) NOT NULL, revision integer NOT NULL,
        kind varchar(16) NOT NULL CHECK (kind IN ('general','u1')), base_shared_id varchar(36),
        profile jsonb NOT NULL CHECK (jsonb_typeof(profile) = 'object'), canonical_checksum varchar(64) NOT NULL,
        fetched_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (workspace_id, connection_id, revision_id),
        UNIQUE (workspace_id, connection_id, shared_id, revision_id)
    )''')
    op.execute("""CREATE FUNCTION reject_shared_character_snapshot_update() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'shared character snapshot is immutable'; END; $$""")
    op.execute('CREATE TRIGGER shared_character_snapshot_immutable BEFORE UPDATE ON shared_character_snapshots FOR EACH ROW EXECUTE FUNCTION reject_shared_character_snapshot_update()')
    op.execute('''CREATE TABLE shared_character_adoptions (
        workspace_id varchar(64) NOT NULL, connection_id varchar(64) NOT NULL, shared_id varchar(36) NOT NULL,
        revision_id varchar(36) NOT NULL, principal_id varchar(64) NOT NULL REFERENCES principals(id),
        adopted_at timestamptz NOT NULL DEFAULT now(), version integer NOT NULL DEFAULT 1 CHECK (version > 0),
        PRIMARY KEY (workspace_id, connection_id, shared_id),
        FOREIGN KEY (workspace_id, connection_id, shared_id, revision_id)
          REFERENCES shared_character_snapshots(workspace_id, connection_id, shared_id, revision_id)
    )''')
    op.execute('''CREATE TABLE shared_character_previews (
        preview_id varchar(64) PRIMARY KEY, workspace_id varchar(64) NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
        principal_id varchar(64) NOT NULL REFERENCES principals(id), connection_id varchar(64) NOT NULL,
        base_url text NOT NULL, owner_user_id varchar(200) NOT NULL, revision_data jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(), UNIQUE (workspace_id, principal_id, preview_id)
    )''')
    op.execute('''CREATE TABLE shared_character_receipts (
        workspace_id varchar(64) NOT NULL, principal_id varchar(64) NOT NULL, idempotency_key varchar(256) NOT NULL,
        preview_id varchar(64) NOT NULL, request_digest varchar(64) NOT NULL, result jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY(workspace_id, principal_id, idempotency_key),
        FOREIGN KEY (workspace_id, principal_id, preview_id) REFERENCES shared_character_previews(workspace_id, principal_id, preview_id)
    )''')
    op.execute('''CREATE TABLE shared_character_links (
        workspace_id varchar(64) NOT NULL, connection_id varchar(64) NOT NULL, shared_id varchar(36) NOT NULL,
        project_id varchar(64), component_id varchar(64), identity_pack_id varchar(64), catalog_character_id varchar(64),
        created_at timestamptz NOT NULL DEFAULT now(),
        FOREIGN KEY (workspace_id, connection_id, shared_id) REFERENCES shared_character_adoptions(workspace_id, connection_id, shared_id) ON DELETE CASCADE,
        FOREIGN KEY (workspace_id, project_id, component_id) REFERENCES variation_prompt_components(workspace_id, project_id, id) ON DELETE CASCADE,
        FOREIGN KEY (workspace_id, project_id, identity_pack_id) REFERENCES character_identity_packs(workspace_id, project_id, id) ON DELETE CASCADE,
        FOREIGN KEY (workspace_id, catalog_character_id) REFERENCES character_catalog_characters(workspace_id, character_id) ON DELETE CASCADE,
        CHECK ((component_id IS NOT NULL AND identity_pack_id IS NULL AND catalog_character_id IS NULL AND project_id IS NOT NULL)
            OR (component_id IS NULL AND identity_pack_id IS NOT NULL AND catalog_character_id IS NULL AND project_id IS NOT NULL)
            OR (component_id IS NULL AND identity_pack_id IS NULL AND catalog_character_id IS NOT NULL AND project_id IS NULL))
    )''')
    for column in ('component_id', 'identity_pack_id', 'catalog_character_id'):
        op.execute(f'CREATE UNIQUE INDEX uq_scl_{column} ON shared_character_links(workspace_id, connection_id, shared_id, {column}) WHERE {column} IS NOT NULL')


def downgrade():
    for name in ('shared_character_links', 'shared_character_receipts', 'shared_character_previews', 'shared_character_adoptions', 'shared_character_snapshots'):
        op.drop_table(name)
    op.execute('DROP FUNCTION reject_shared_character_snapshot_update()')
