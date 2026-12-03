"""Add the local image-tool execution lane.

``0052_image_transform_executor`` branches from the same parent.  Replacing the
executor CHECK with a fixed literal would drop whichever local executor was
applied first and fail validation on its existing rows, so read the current
definition from the catalog and add/remove only ``local_image_tool``.
"""

from alembic import op

revision = "0052_image_tools"
down_revision = "0051_h3_refmod"
branch_labels = None
depends_on = None

_OWN_KIND = "local_image_tool"
# Keep the same order as the models.py CHECK.
_LOCAL_KINDS = ("local_media", "local_image_tool")
_LOCAL_REFS_NULL = (
    "workflow_definition_id IS NULL AND workflow_version_id IS NULL "
    "AND workflow_hash IS NULL AND compiled_graph_hash IS NULL "
    "AND compiler_version IS NULL AND provider_id IS NULL AND model_id IS NULL"
)


def _set_local_executor_sql(*, enabled: bool) -> str:
    local_kinds = ", ".join(f"'{kind}'" for kind in _LOCAL_KINDS)
    return f"""DO $$
DECLARE
    current_def text;
    candidate text;
    kind_list text := '''comfy'',''remote_image'',''remote_video''';
    local_clause text := '';
BEGIN
    SELECT pg_get_constraintdef(c.oid) INTO current_def
    FROM pg_constraint c
    WHERE c.conname = 'ck_execution_manifest_executor_kind'
      AND c.conrelid = 'execution_manifests'::regclass;
    FOREACH candidate IN ARRAY ARRAY[{local_kinds}] LOOP
        IF (candidate = '{_OWN_KIND}' AND {'TRUE' if enabled else 'FALSE'})
           OR (candidate <> '{_OWN_KIND}'
               AND position(quote_literal(candidate) IN coalesce(current_def, '')) > 0) THEN
            kind_list := kind_list || ',' || quote_literal(candidate);
            local_clause := local_clause || ' OR (executor_kind = ' || quote_literal(candidate)
                || ' AND {_LOCAL_REFS_NULL})';
        END IF;
    END LOOP;
    ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs;
    ALTER TABLE execution_manifests DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind;
    EXECUTE 'ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_kind '
        || 'CHECK (executor_kind IN (' || kind_list || '))';
    EXECUTE 'ALTER TABLE execution_manifests ADD CONSTRAINT ck_execution_manifest_executor_refs CHECK ('
        || '(executor_kind = ''comfy'' AND workflow_definition_id IS NOT NULL '
        || 'AND workflow_version_id IS NOT NULL AND workflow_hash IS NOT NULL '
        || 'AND compiled_graph_hash IS NOT NULL AND compiler_version IS NOT NULL '
        || 'AND provider_id IS NULL AND model_id IS NULL) OR '
        || '(executor_kind IN (''remote_image'',''remote_video'') '
        || 'AND workflow_definition_id IS NULL AND workflow_version_id IS NULL '
        || 'AND workflow_hash IS NULL AND compiled_graph_hash IS NULL '
        || 'AND compiler_version IS NULL AND provider_id IS NOT NULL AND model_id IS NOT NULL)'
        || local_clause || ')';
END $$"""


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Image Tools migration requires PostgreSQL 16")
    op.execute(_set_local_executor_sql(enabled=True))


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Image Tools migration requires PostgreSQL 16")
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM execution_manifests
                WHERE executor_kind = 'local_image_tool'
            ) THEN
                RAISE EXCEPTION 'cannot downgrade while local image-tool manifests exist';
            END IF;
        END $$"""
    )
    op.execute(_set_local_executor_sql(enabled=False))
