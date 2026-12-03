"""Image Transform用local_media executorをExecution Manifestへ追加する。

``0052_image_tools`` と同じ親から分岐するため、CHECK制約を固定文字列で丸ごと
置き換えると、先に適用されたもう一方のlocal executorを消してしまい、既存行の
検証で失敗する。現在の制約定義をcatalogから読み、自分の ``local_media`` だけを
追加・削除して、他のlocal executorは維持する。
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0052_image_transform_executor"
down_revision: str | None = "0051_h3_refmod"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OWN_KIND = "local_media"
# 表示順とmodels.pyのCHECK順を一致させる。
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
        raise RuntimeError("Image Transform migration requires PostgreSQL 16")
    op.execute(_set_local_executor_sql(enabled=True))


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Image Transform migration requires PostgreSQL 16")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM execution_manifests WHERE executor_kind = 'local_media') THEN "
        "RAISE EXCEPTION 'cannot downgrade manifests containing local_media execution'; "
        "END IF; "
        "IF EXISTS (SELECT 1 FROM runs WHERE request_json->>'executor_kind' = 'local_media') THEN "
        "RAISE EXCEPTION 'cannot downgrade runs containing local_media execution'; "
        "END IF; END $$"
    )
    op.execute(_set_local_executor_sql(enabled=False))
