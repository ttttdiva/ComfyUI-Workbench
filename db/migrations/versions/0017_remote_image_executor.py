"""Generalise ExecutionManifest for server-owned remote image executors.

Comfy manifests retain their verified workflow references.  Remote image
manifests instead pin provider/model identifiers and intentionally carry no
workflow graph foreign keys or hashes.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0017_remote_image_executor"
down_revision: str | None = "0016_prompt_generation_purpose"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Remote image executor migration requires PostgreSQL 16")

    op.execute(
        "ALTER TABLE execution_manifests "
        "ADD COLUMN IF NOT EXISTS executor_kind VARCHAR(24) NOT NULL DEFAULT 'comfy', "
        "ADD COLUMN IF NOT EXISTS provider_id VARCHAR(80), "
        "ADD COLUMN IF NOT EXISTS model_id VARCHAR(160)"
    )
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_definition_id DROP NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_version_id DROP NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_hash DROP NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN compiled_graph_hash DROP NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN compiler_version DROP NOT NULL")

    # Replace any stale same-name guards while remaining safe for databases
    # whose foundation was created from the current ORM metadata.
    op.execute(
        """DO $$
        DECLARE name TEXT;
        BEGIN
            FOR name IN
                SELECT c.conname
                FROM pg_constraint c
                WHERE c.conrelid = format('%I.%I', current_schema(), 'execution_manifests')::regclass
                  AND c.contype = 'c'
                  AND c.conname IN ('ck_execution_manifest_executor_kind', 'ck_execution_manifest_executor_refs')
            LOOP
                EXECUTE format('ALTER TABLE execution_manifests DROP CONSTRAINT %I', name);
            END LOOP;
        END $$"""
    )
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
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_execution_manifests_executor_provider_model "
        "ON execution_manifests (workspace_id, project_id, executor_kind, provider_id, model_id)"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Remote image executor migration requires PostgreSQL 16")

    # A downgrade to 0016 cannot represent provider-backed lineage.  Fail
    # before mutating the schema rather than silently deleting the executor
    # discriminator/provider metadata from a live run.
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM execution_manifests
                WHERE executor_kind = 'remote_image'
            ) THEN
                RAISE EXCEPTION 'cannot downgrade remote image manifests to revision 0016';
            END IF;
            IF EXISTS (
                SELECT 1 FROM execution_manifests
                WHERE executor_kind <> 'comfy'
                   OR workflow_definition_id IS NULL
                   OR workflow_version_id IS NULL
                   OR workflow_hash IS NULL
                   OR compiled_graph_hash IS NULL
                   OR compiler_version IS NULL
            ) THEN
                RAISE EXCEPTION 'cannot downgrade manifests with incomplete Comfy workflow lineage';
            END IF;
        END $$"""
    )
    op.execute("DROP INDEX IF EXISTS ix_execution_manifests_executor_provider_model")
    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs")
    op.execute("ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_definition_id SET NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_version_id SET NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN workflow_hash SET NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN compiled_graph_hash SET NOT NULL")
    op.execute("ALTER TABLE execution_manifests ALTER COLUMN compiler_version SET NOT NULL")
    op.execute("ALTER TABLE execution_manifests DROP COLUMN IF EXISTS model_id")
    op.execute("ALTER TABLE execution_manifests DROP COLUMN IF EXISTS provider_id")
    op.execute("ALTER TABLE execution_manifests DROP COLUMN IF EXISTS executor_kind")
