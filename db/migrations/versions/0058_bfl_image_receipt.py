"""BFL画像の照会先を非公開のfenced receiptへ保存する。

Foundation revisionは現行ORM metadataから ``runs`` を作るため、新規DBでも
0058到達時点でnullable JSONB列が存在することがある。upgradeはADD COLUMNの
所有を決める前に形状を検証し、同名でも形状が違う列はoperator errorとして
黙って受け入れない。
"""

from collections.abc import Mapping

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0058_bfl_image_receipt"
down_revision = "0057_final_character_swap_contract_reset"
branch_labels = None
depends_on = None


_TABLE = "runs"
_COLUMN = "provider_execution_receipt"
_INSPECTION_UNAVAILABLE = object()


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("BFL image receipt migration requires PostgreSQL 16")
    return bind


def _existing_receipt_column(
    bind: sa.Connection,
) -> Mapping[str, object] | None | object:
    """検査済みreceipt列またはoffline SQL用のmarkerを返す。

    Alembicのoffline ``MockConnection`` はPostgreSQL dialectを持つがinspection
    実装を持たない。その場合は呼び出し側が同等のcatalog guardを出力し、
    ``alembic ... --sql`` を生成可能にする。
    """

    try:
        columns = sa.inspect(bind).get_columns(_TABLE)
    except sa.exc.NoInspectionAvailable:
        return _INSPECTION_UNAVAILABLE
    except sa.exc.NoSuchTableError as exc:
        raise RuntimeError("0058_bfl_image_receipt requires the runs table") from exc
    return next((column for column in columns if column.get("name") == _COLUMN), None)


def _validate_existing_receipt_column(column: Mapping[str, object]) -> None:
    actual_type = column.get("type")
    actual_nullable = column.get("nullable")
    if isinstance(actual_type, postgresql.JSONB) and actual_nullable is True:
        return
    raise RuntimeError(
        "0058_bfl_image_receipt found incompatible existing column "
        f"{_TABLE}.{_COLUMN}: type={actual_type!s}, nullable={actual_nullable!r}; "
        "expected PostgreSQL JSONB nullable=True"
    )


_OFFLINE_UPGRADE_GUARD = """
DO $$
DECLARE
    actual_type text;
    actual_nullable boolean;
BEGIN
    SELECT format_type(att.atttypid, att.atttypmod), NOT att.attnotnull
      INTO actual_type, actual_nullable
      FROM pg_attribute AS att
      JOIN pg_class AS tbl ON tbl.oid = att.attrelid
      JOIN pg_namespace AS ns ON ns.oid = tbl.relnamespace
     WHERE ns.nspname = current_schema()
       AND tbl.relname = 'runs'
       AND att.attname = 'provider_execution_receipt'
       AND NOT att.attisdropped;

    IF NOT FOUND THEN
        ALTER TABLE runs ADD COLUMN provider_execution_receipt JSONB;
    ELSIF actual_type <> 'jsonb' OR actual_nullable IS DISTINCT FROM TRUE THEN
        RAISE EXCEPTION
            '0058_bfl_image_receipt found incompatible existing column runs.provider_execution_receipt: type=%, nullable=%; expected PostgreSQL JSONB nullable=True',
            actual_type, actual_nullable;
    END IF;
END $$;
"""


_OFFLINE_DOWNGRADE_GUARD = """
DO $$
DECLARE
    actual_type text;
    actual_nullable boolean;
BEGIN
    SELECT format_type(att.atttypid, att.atttypmod), NOT att.attnotnull
      INTO actual_type, actual_nullable
      FROM pg_attribute AS att
      JOIN pg_class AS tbl ON tbl.oid = att.attrelid
      JOIN pg_namespace AS ns ON ns.oid = tbl.relnamespace
     WHERE ns.nspname = current_schema()
       AND tbl.relname = 'runs'
       AND att.attname = 'provider_execution_receipt'
       AND NOT att.attisdropped;

    IF FOUND AND (actual_type <> 'jsonb' OR actual_nullable IS DISTINCT FROM TRUE) THEN
        RAISE EXCEPTION
            '0058_bfl_image_receipt found incompatible existing column runs.provider_execution_receipt during downgrade: type=%, nullable=%; expected PostgreSQL JSONB nullable=True',
            actual_type, actual_nullable;
    END IF;
END $$;
"""


def upgrade() -> None:
    bind = _require_postgres()
    existing = _existing_receipt_column(bind)
    if existing is _INSPECTION_UNAVAILABLE:
        op.execute(_OFFLINE_UPGRADE_GUARD)
    elif existing is None:
        op.add_column(
            _TABLE,
            sa.Column(_COLUMN, postgresql.JSONB(), nullable=True),
        )
    else:
        _validate_existing_receipt_column(existing)


def downgrade() -> None:
    bind = _require_postgres()
    existing = _existing_receipt_column(bind)
    if existing is _INSPECTION_UNAVAILABLE:
        # 現行ORMが作った列はこのhistorical revisionより前から存在し得る。
        # offline downgradeでも保持し、operatorが形状を変えていればcatalog
        # guardでfail-closedにする。
        op.execute(_OFFLINE_DOWNGRADE_GUARD)
    elif existing is not None:
        # 0001が現行metadataから作った列を識別するdurableな所有markerはない。
        # 検証済みの既存contractを保持し、現行ORMを壊すdropを避ける。
        _validate_existing_receipt_column(existing)
