"""Persist the server-owned Core Image selection/workflow binding.

Core Image batches must not reconstruct a model or workflow from a browser
label after preview.  The binding is stored on the Render Profile and copied
into the immutable Compose Plan so a restarted worker can verify the exact
catalog selection and Workflow Registry hashes before submitting to ComfyUI.
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


revision: str = "0037_core_image_execution_binding"
down_revision: str | None = "0036_compare_principal_idempotency"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres():
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Core Image execution binding migration requires PostgreSQL 16")
    return bind


def _add_constraint(table: str, name: str, expression: str) -> None:
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        f"'{name}' AND conrelid = format('%I.%I', current_schema(), '{table}')::regclass) THEN "
        f"ALTER TABLE {table} ADD CONSTRAINT {name} {expression}; "
        "END IF; END $$"
    )


def _add_object_constraint(table: str, name: str) -> None:
    _add_constraint(table, name, "CHECK (image_execution_binding_json IS NULL OR jsonb_typeof(image_execution_binding_json) = 'object')")


def _table_exists(bind: sa.Connection, name: str) -> bool:
    try:
        return bool(sa.inspect(bind).has_table(name))
    except sa.exc.NoInspectionAvailable:
        return False


def upgrade() -> None:
    bind = _require_postgres()
    op.execute("ALTER TABLE render_profiles ADD COLUMN IF NOT EXISTS image_execution_binding_json JSONB")
    op.execute(
        "ALTER TABLE compose_plans "
        "ADD COLUMN IF NOT EXISTS image_execution_binding_json JSONB, "
        "ADD COLUMN IF NOT EXISTS identity_version_checksum VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS pattern_version_checksums_json JSONB NOT NULL DEFAULT '{}'::jsonb, "
        "ADD COLUMN IF NOT EXISTS execution_binding_checksum VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(256), "
        "ADD COLUMN IF NOT EXISTS request_digest VARCHAR(64)"
    )
    _add_object_constraint("render_profiles", "ck_render_profile_image_binding_object")
    _add_object_constraint("compose_plans", "ck_compose_plan_image_binding_object")
    _add_constraint("compose_plans", "ck_compose_plan_pattern_checksums_object", "CHECK (pattern_version_checksums_json IS NOT NULL AND jsonb_typeof(pattern_version_checksums_json) = 'object')")
    _add_constraint("compose_plans", "ck_compose_plan_identity_checksum", "CHECK (identity_version_checksum IS NULL OR identity_version_checksum ~ '^[a-f0-9]{64}$')")
    _add_constraint("compose_plans", "ck_compose_plan_binding_checksum", "CHECK (execution_binding_checksum IS NULL OR execution_binding_checksum ~ '^[a-f0-9]{64}$')")
    _add_constraint("compose_plans", "ck_compose_plan_request_digest", "CHECK (request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$')")
    _add_constraint("compose_plans", "fk_compose_plan_principal", "FOREIGN KEY (principal_id) REFERENCES principals (id) ON DELETE RESTRICT")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_compose_plan_principal_idempotency ON compose_plans (principal_id, workspace_id, project_id, idempotency_key)")
    if not _table_exists(bind, "render_profile_image_bindings"):
        op.create_table(
            "render_profile_image_bindings",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("workspace_id", sa.String(length=64), nullable=False),
            sa.Column("project_id", sa.String(length=64), nullable=False),
            sa.Column("render_profile_id", sa.String(length=64), nullable=False),
            sa.Column("image_model_selection_id", sa.String(length=176), nullable=False),
            sa.Column("image_model_descriptor_id", sa.String(length=176), nullable=False),
            sa.Column("image_selection_json", JSONB(), nullable=False),
            sa.Column("provider_model_id", sa.String(length=240), nullable=False),
            sa.Column("executor_kind", sa.String(length=24), nullable=False, server_default="comfy"),
            sa.Column("workflow_definition_id", sa.String(length=64), nullable=False),
            sa.Column("workflow_version_id", sa.String(length=64), nullable=False),
            sa.Column("workflow_hash", sa.String(length=64), nullable=False),
            sa.Column("compiled_graph_hash", sa.String(length=64), nullable=False),
            sa.Column("compiler_version", sa.String(length=80), nullable=False),
            sa.Column("selection_capability_ids_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("required_capability_ids_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("required_model_ids_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("required_custom_nodes_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("binding_checksum", sa.String(length=64), nullable=False),
            sa.Column("immutable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("principal_id", sa.String(length=64), nullable=False),
            sa.Column("idempotency_key", sa.String(length=256), nullable=False),
            sa.Column("request_digest", sa.String(length=64), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["workspace_id", "project_id", "render_profile_id"], ["render_profiles.workspace_id", "render_profiles.project_id", "render_profiles.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["workspace_id", "project_id", "workflow_definition_id"], ["workflow_definitions.workspace_id", "workflow_definitions.project_id", "workflow_definitions.id"], ondelete="RESTRICT"),
            sa.ForeignKeyConstraint(["workspace_id", "project_id", "workflow_version_id"], ["workflow_versions.workspace_id", "workflow_versions.project_id", "workflow_versions.id"], ondelete="RESTRICT"),
            sa.ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("workspace_id", "project_id", "render_profile_id", name="uq_render_profile_image_binding_profile"),
            sa.UniqueConstraint("principal_id", "workspace_id", "project_id", "idempotency_key", name="uq_render_profile_image_binding_idempotency"),
            sa.CheckConstraint("executor_kind = 'comfy'", name="ck_render_profile_image_binding_executor"),
            sa.CheckConstraint("jsonb_typeof(image_selection_json) = 'object'", name="ck_render_profile_image_binding_selection"),
            sa.CheckConstraint("binding_checksum ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_checksum"),
            sa.CheckConstraint("workflow_hash ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_workflow_hash"),
            sa.CheckConstraint("compiled_graph_hash ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_compiled_hash"),
            sa.CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_render_profile_image_binding_request_digest"),
            sa.CheckConstraint("immutable = TRUE", name="ck_render_profile_image_binding_immutable"),
        )


def downgrade() -> None:
    _require_postgres()
    op.execute(
        "DO $$ BEGIN "
        "IF to_regclass('public.render_profile_image_bindings') IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM render_profile_image_bindings) THEN "
        "RAISE EXCEPTION 'cannot downgrade Core Image execution binding while durable crosswalk rows exist'; "
        "END IF; "
        "IF EXISTS (SELECT 1 FROM render_profiles WHERE image_execution_binding_json IS NOT NULL) "
        "OR EXISTS (SELECT 1 FROM compose_plans WHERE image_execution_binding_json IS NOT NULL) THEN "
        "RAISE EXCEPTION 'cannot downgrade Core Image execution binding while rows are pinned'; "
        "END IF; END $$"
    )
    op.execute("DROP TABLE IF EXISTS render_profile_image_bindings")
    op.execute("ALTER TABLE render_profiles DROP CONSTRAINT IF EXISTS ck_render_profile_image_binding_object")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_image_binding_object")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_pattern_checksums_object")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_identity_checksum")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_binding_checksum")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_request_digest")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS fk_compose_plan_principal")
    op.execute("DROP INDEX IF EXISTS uq_compose_plan_principal_idempotency")
    op.execute("ALTER TABLE render_profiles DROP COLUMN IF EXISTS image_execution_binding_json")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS image_execution_binding_json")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS identity_version_checksum")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS pattern_version_checksums_json")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS execution_binding_checksum")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS principal_id")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS idempotency_key")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS request_digest")
