"""Reinforce the MOSS caption result triplet check.

Revision ID: 0066_moss_caption_result_triplet
Revises: 0065_moss_caption_jobs

Databases that already applied 0065 keep the original check, which treats a
missing key as SQL NULL and therefore accepts it. This revision installs the
same non-NULL predicate as the corrected 0065, under the same constraint name.
It does not update or delete item rows. If an existing row would violate the
reinforced check, the migration raises and leaves the table unchanged.
"""

from __future__ import annotations

from alembic import op

revision: str = "0066_moss_caption_result_triplet"
down_revision: str | None = "0065_moss_caption_jobs"
branch_labels: str | None = None
depends_on: str | None = None

_CONSTRAINT = "ck_moss_caption_items_result_triplet"
_TABLE = "moss_caption_job_items"

RESULT_TRIPLET_CHECK_SQL = (
    "CASE "
    "WHEN result_json IS NULL THEN TRUE "
    "WHEN jsonb_typeof(result_json) IS DISTINCT FROM 'object' THEN FALSE "
    "WHEN NOT (result_json ? 'long' AND result_json ? 'medium' AND result_json ? 'short') THEN FALSE "
    "WHEN (result_json - 'long' - 'medium' - 'short') IS DISTINCT FROM '{}'::jsonb THEN FALSE "
    "WHEN jsonb_typeof(result_json->'long') IS DISTINCT FROM 'string' "
    "OR jsonb_typeof(result_json->'medium') IS DISTINCT FROM 'string' "
    "OR jsonb_typeof(result_json->'short') IS DISTINCT FROM 'string' THEN FALSE "
    "WHEN COALESCE(length(result_json->>'long'), 0) = 0 "
    "OR COALESCE(length(result_json->>'medium'), 0) = 0 "
    "OR COALESCE(length(result_json->>'short'), 0) = 0 THEN FALSE "
    "ELSE TRUE END"
)

# Predicate applied by 0065 before this reinforcement. Downgrade restores it
# and does not rewrite rows.
LEGACY_RESULT_TRIPLET_CHECK_SQL = (
    "result_json IS NULL OR (jsonb_typeof(result_json) = 'object' "
    "AND (result_json - 'long' - 'medium' - 'short') = '{}'::jsonb "
    "AND jsonb_typeof(result_json->'long') = 'string' AND length(result_json->>'long') > 0 "
    "AND jsonb_typeof(result_json->'medium') = 'string' AND length(result_json->>'medium') > 0 "
    "AND jsonb_typeof(result_json->'short') = 'string' AND length(result_json->>'short') > 0)"
)


def _reject_existing_rows(expression: str) -> None:
    # Plain SQL, not a bound text() clause: the predicate contains ``?`` and
    # the message is assembled with cast(), so no bind markers are introduced.
    op.execute(
        "DO $$\n"
        "DECLARE\n"
        "  rejected bigint;\n"
        "BEGIN\n"
        "  SELECT count(*) INTO rejected\n"
        "  FROM moss_caption_job_items\n"
        f"  WHERE NOT ({expression});\n"
        "  IF rejected > 0 THEN\n"
        "    RAISE EXCEPTION USING MESSAGE = 'ck_moss_caption_items_result_triplet refuses '\n"
        "      || cast(rejected as text) || ' existing rows; no rows were changed';\n"
        "  END IF;\n"
        "END\n"
        "$$"
    )


def _replace(expression: str) -> None:
    _reject_existing_rows(expression)
    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(_CONSTRAINT, _TABLE, expression)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("MOSS caption migration is PostgreSQL-only")
    _replace(RESULT_TRIPLET_CHECK_SQL)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("MOSS caption migration is PostgreSQL-only")
    _replace(LEGACY_RESULT_TRIPLET_CHECK_SQL)
