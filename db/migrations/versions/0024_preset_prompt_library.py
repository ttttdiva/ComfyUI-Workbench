"""Add durable Generation Preset / Prompt Library identity tables.

Preset rows are deliberately separate from the Prompt Program V2 tables.  A
stable preset identity carries scope/owner/status and points at its latest
revision; all user-editable fields live in append-only immutable revision
rows.  The migration is schema-only: server-owned Prompt Program/Schema
provisioning runs from the API startup lifecycle after migrations complete.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0024_preset_prompt_library"
down_revision: str | None = "0023_variation_prompt_program"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Preset Prompt Library migration requires PostgreSQL 16")


def _add_constraint(sql: str) -> None:
    # PostgreSQL has no ``ADD CONSTRAINT IF NOT EXISTS``.  Keep retries after
    # an interrupted migration harmless while still surfacing real errors.
    op.execute(
        "DO $$ BEGIN "
        f"{sql}; "
        "EXCEPTION WHEN duplicate_object THEN NULL; END $$"
    )


def upgrade() -> None:
    _require_postgres()

    # The deferred latest pointer is the only cycle between stable and
    # revision tables.  It lets one transaction insert both rows without a
    # nullable pointer that could be observed by a concurrent reader.
    op.execute(
        """CREATE TABLE IF NOT EXISTS presets (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            owner_principal_id VARCHAR(64) NOT NULL,
            latest_revision_id VARCHAR(64) NOT NULL,
            status VARCHAR(16) NOT NULL DEFAULT 'active',
            deleted_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_presets PRIMARY KEY (id),
            CONSTRAINT uq_preset_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT fk_preset_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_preset_owner_principal FOREIGN KEY (owner_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_preset_status CHECK (status IN ('active','deleted')),
            CONSTRAINT ck_preset_deleted_status CHECK
                ((status = 'deleted' AND deleted_at IS NOT NULL) OR
                 (status = 'active' AND deleted_at IS NULL))
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS preset_revisions (
            id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            preset_id VARCHAR(64) NOT NULL,
            owner_principal_id VARCHAR(64) NOT NULL,
            revision INTEGER NOT NULL,
            name VARCHAR(160) NOT NULL,
            description VARCHAR(500) NOT NULL DEFAULT '',
            prompt_json JSONB NOT NULL DEFAULT '\"\"'::jsonb,
            image_settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            generation_settings_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            attachments_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            model_id VARCHAR(160),
            model_family VARCHAR(160),
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            checksum VARCHAR(64) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_by_principal_id VARCHAR(64) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT pk_preset_revisions PRIMARY KEY (id),
            CONSTRAINT uq_preset_revision_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_preset_revision_number UNIQUE (workspace_id, project_id, preset_id, revision),
            CONSTRAINT fk_preset_revision_project FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_preset_revision_preset FOREIGN KEY (workspace_id, project_id, preset_id)
                REFERENCES presets(workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_preset_revision_owner_principal FOREIGN KEY (owner_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT fk_preset_revision_created_principal FOREIGN KEY (created_by_principal_id)
                REFERENCES principals(id) ON DELETE RESTRICT,
            CONSTRAINT ck_preset_revision_number CHECK (revision >= 1),
            CONSTRAINT ck_preset_revision_name CHECK (length(trim(name)) > 0),
            CONSTRAINT ck_preset_revision_image_settings CHECK
                (jsonb_typeof(image_settings_json) = 'object'),
            CONSTRAINT ck_preset_revision_generation_settings CHECK
                (jsonb_typeof(generation_settings_json) = 'object'),
            CONSTRAINT ck_preset_revision_attachments CHECK
                (jsonb_typeof(attachments_json) = 'array'),
            CONSTRAINT ck_preset_revision_metadata CHECK
                (jsonb_typeof(metadata_json) = 'object'),
            CONSTRAINT ck_preset_revision_checksum CHECK (checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_preset_revision_immutable CHECK (immutable = TRUE)
        )"""
    )
    _add_constraint(
        "ALTER TABLE presets ADD CONSTRAINT fk_preset_latest_revision_scope FOREIGN KEY "
        "(workspace_id, project_id, latest_revision_id) REFERENCES "
        "preset_revisions(workspace_id, project_id, id) ON DELETE RESTRICT "
        "DEFERRABLE INITIALLY DEFERRED"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_presets_scope_owner_status_created "
        "ON presets(workspace_id, project_id, owner_principal_id, status, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_presets_scope_updated "
        "ON presets(workspace_id, project_id, updated_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_preset_revisions_scope_preset_revision "
        "ON preset_revisions(workspace_id, project_id, preset_id, revision)"
    )


def downgrade() -> None:
    _require_postgres()
    # Never erase user-owned immutable history as an incidental downgrade.
    op.execute(
        """DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM preset_revisions)
               OR EXISTS (SELECT 1 FROM presets) THEN
                RAISE EXCEPTION 'cannot downgrade preset prompt library while preset rows exist';
            END IF;
        END $$"""
    )
    op.execute("ALTER TABLE presets DROP CONSTRAINT IF EXISTS fk_preset_latest_revision_scope")
    op.execute("DROP TABLE IF EXISTS preset_revisions CASCADE")
    op.execute("DROP TABLE IF EXISTS presets CASCADE")

