"""Backfill and quarantine legacy PromptRevision asset snapshots.

Rows created before the immutable version references were introduced may not
be safe to expose as a contract revision.  This migration reconstructs the
three version IDs/checksums and request digest from the scoped job/assets when
possible; anything still incomplete is explicitly marked ``blocked`` and is
handled by the API's ``repair_required`` gate.  The scoped ``FOREIGN KEY``
constraints from 0005 remain the authority for all recovered asset IDs.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0006_prompt_revision_snapshot_repair"
down_revision: str | None = "0005a_alembic_version_width"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _constraint(name: str, table: str, definition: str) -> None:
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        f"'{name}') THEN ALTER TABLE {table} ADD CONSTRAINT {name} {definition}; END IF; "
        "END $$"
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant migrations require PostgreSQL 16")

    op.execute(
        "ALTER TABLE llm_prompt_revisions "
        "ADD COLUMN IF NOT EXISTS snapshot_status VARCHAR(16) NOT NULL DEFAULT 'ready', "
        "ADD COLUMN IF NOT EXISTS snapshot_repair_reason VARCHAR(256)"
    )

    # First recover the immutable asset IDs and request digest from the
    # revision's scoped draft/job lineage.  Every join includes workspace and
    # project so a same-named opaque ID in another tenant cannot be adopted.
    op.execute(
        "UPDATE llm_prompt_revisions AS r SET "
        "system_instruction_version_id = COALESCE(r.system_instruction_version_id, j.system_instruction_id), "
        "few_shot_set_version_id = COALESCE(r.few_shot_set_version_id, j.few_shot_set_id), "
        "output_format_version_id = COALESCE(r.output_format_version_id, j.output_format_id), "
        "input_checksum = COALESCE(r.input_checksum, j.request_digest) "
        "FROM llm_prompt_drafts AS d "
        "JOIN llm_prompt_generation_jobs AS j ON j.workspace_id = d.workspace_id "
        "AND j.project_id = d.project_id AND j.id = d.job_id "
        "WHERE r.workspace_id = d.workspace_id AND r.project_id = d.project_id "
        "AND r.draft_id = d.id"
    )
    op.execute(
        "UPDATE llm_prompt_revisions AS r SET asset_checksums_json = "
        "jsonb_build_object("
        "'system', COALESCE(r.asset_checksums_json->>'system', si.checksum), "
        "'few_shot', COALESCE(r.asset_checksums_json->>'few_shot', fs.checksum), "
        "'output_format', COALESCE(r.asset_checksums_json->>'output_format', ofm.checksum)) "
        "FROM llm_system_instructions AS si "
        "JOIN llm_few_shot_sets AS fs ON fs.workspace_id = si.workspace_id "
        "AND fs.project_id = si.project_id "
        "JOIN llm_output_formats AS ofm ON ofm.workspace_id = si.workspace_id "
        "AND ofm.project_id = si.project_id "
        "WHERE r.workspace_id = si.workspace_id AND r.project_id = si.project_id "
        "AND r.system_instruction_version_id = si.id "
        "AND r.few_shot_set_version_id = fs.id "
        "AND r.output_format_version_id = ofm.id"
    )

    op.execute(
        "UPDATE llm_prompt_revisions SET snapshot_status = 'ready', snapshot_repair_reason = NULL "
        "WHERE system_instruction_version_id IS NOT NULL "
        "AND few_shot_set_version_id IS NOT NULL "
        "AND output_format_version_id IS NOT NULL "
        "AND input_checksum ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'system') ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'few_shot') ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'output_format') ~ '^[a-f0-9]{64}$'"
    )
    op.execute(
        "UPDATE llm_prompt_revisions SET snapshot_status = 'blocked', "
        "snapshot_repair_reason = 'repair_required: legacy prompt revision snapshot could not be reconstructed' "
        "WHERE NOT (system_instruction_version_id IS NOT NULL "
        "AND few_shot_set_version_id IS NOT NULL "
        "AND output_format_version_id IS NOT NULL "
        "AND input_checksum ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'system') ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'few_shot') ~ '^[a-f0-9]{64}$' "
        "AND (asset_checksums_json->>'output_format') ~ '^[a-f0-9]{64}$')"
    )

    _constraint(
        "ck_llm_revision_snapshot_status",
        "llm_prompt_revisions",
        "CHECK (snapshot_status IN ('ready','blocked'))",
    )
    _constraint(
        "ck_llm_revision_snapshot_complete",
        "llm_prompt_revisions",
        "CHECK (snapshot_status = 'blocked' OR ("
        "system_instruction_version_id IS NOT NULL AND "
        "few_shot_set_version_id IS NOT NULL AND "
        "output_format_version_id IS NOT NULL AND "
        "input_checksum ~ '^[a-f0-9]{64}$' AND "
        "(asset_checksums_json->>'system') ~ '^[a-f0-9]{64}$' AND "
        "(asset_checksums_json->>'few_shot') ~ '^[a-f0-9]{64}$' AND "
        "(asset_checksums_json->>'output_format') ~ '^[a-f0-9]{64}$'))",
    )
    # Re-state the composite FOREIGN KEY guards here for upgrade paths that
    # started from a metadata-created 0003 database.  The catalog guard makes
    # this idempotent when 0005 already installed them.
    _constraint(
        "fk_llm_revision_system_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, system_instruction_version_id) "
        "REFERENCES llm_system_instructions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_revision_few_shot_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, few_shot_set_version_id) "
        "REFERENCES llm_few_shot_sets (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_revision_output_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, output_format_version_id) "
        "REFERENCES llm_output_formats (workspace_id, project_id, id) ON DELETE RESTRICT",
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant migrations require PostgreSQL 16")
    op.execute("ALTER TABLE llm_prompt_revisions DROP CONSTRAINT IF EXISTS ck_llm_revision_snapshot_complete")
    op.execute("ALTER TABLE llm_prompt_revisions DROP CONSTRAINT IF EXISTS ck_llm_revision_snapshot_status")
    op.execute("ALTER TABLE llm_prompt_revisions DROP COLUMN IF EXISTS snapshot_repair_reason")
    op.execute("ALTER TABLE llm_prompt_revisions DROP COLUMN IF EXISTS snapshot_status")
