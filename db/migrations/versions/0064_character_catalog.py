"""作品・キャラクター台帳、候補プレビュー、冪等確定記録を追加。

Revision ID: 0064_character_catalog
Revises: 0063_previs_video

この定義は0064時点の固定schema。runtime側のmetadataを参照しない。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0064_character_catalog"
down_revision: str | None = "0063_previs_video"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("キャラクター台帳の migration は PostgreSQL 16 専用です。")
    op.create_table(
        "character_catalog_works",
        sa.Column("work_id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("work_key", sa.String(256), nullable=False),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("canonical_tag", sa.String(160), nullable=False),
        sa.Column("category", sa.String(16), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("workspace_id", "work_key", name="uq_cc_work_natural"),
        sa.UniqueConstraint("workspace_id", "work_id", name="uq_cc_work_scope"),
        sa.CheckConstraint(
            "category IN ('game','manga','anime','other')", name="ck_cc_work_category"
        ),
    )
    op.create_index("ix_cc_work_name", "character_catalog_works", ["workspace_id", "name"])
    op.create_table(
        "character_catalog_characters",
        sa.Column("character_id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("name", sa.String(256), nullable=False),
        sa.Column("canonical_tag", sa.String(160), nullable=False),
        sa.Column("ja_aliases", JSONB, nullable=False),
        # Danbooru未取得はNULLとして保持し、実際の0件と区別する。
        sa.Column("post_count", sa.BigInteger(), nullable=True),
        sa.Column("favorite", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("workspace_id", "canonical_tag", name="uq_cc_character_natural"),
        sa.UniqueConstraint("workspace_id", "character_id", name="uq_cc_character_scope"),
        sa.CheckConstraint(
            "post_count >= 0 AND post_count <= 1000000000", name="ck_cc_character_count"
        ),
        sa.CheckConstraint("jsonb_typeof(ja_aliases) = 'array'", name="ck_cc_character_aliases"),
    )
    op.create_index(
        "ix_cc_character_rank",
        "character_catalog_characters",
        ["workspace_id", "favorite", "post_count"],
    )
    op.create_table(
        "character_catalog_memberships",
        sa.Column("workspace_id", sa.String(64), primary_key=True),
        sa.Column("work_id", sa.String(64), primary_key=True),
        sa.Column("character_id", sa.String(64), primary_key=True),
        sa.Column("evidence", JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "work_id"],
            ["character_catalog_works.workspace_id", "character_catalog_works.work_id"],
            name="fk_cc_membership_work",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "character_id"],
            [
                "character_catalog_characters.workspace_id",
                "character_catalog_characters.character_id",
            ],
            name="fk_cc_membership_character",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("jsonb_typeof(evidence) = 'object'", name="ck_cc_membership_evidence"),
    )
    op.create_index(
        "ix_cc_membership_character",
        "character_catalog_memberships",
        ["workspace_id", "character_id"],
    )
    op.create_table(
        "character_catalog_previews",
        sa.Column("preview_id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("principal_id", sa.String(64), nullable=False),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "workspace_id", "principal_id", "preview_id", name="uq_cc_preview_scope"
        ),
        sa.CheckConstraint("jsonb_typeof(payload) = 'object'", name="ck_cc_preview_payload"),
    )
    op.create_index("ix_cc_preview_expiry", "character_catalog_previews", ["created_at"])
    op.create_table(
        "character_catalog_receipts",
        sa.Column("workspace_id", sa.String(64), primary_key=True),
        sa.Column("principal_id", sa.String(64), primary_key=True),
        sa.Column("idempotency_key", sa.String(256), primary_key=True),
        sa.Column("preview_id", sa.String(64), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("result", JSONB, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "principal_id", "preview_id"],
            [
                "character_catalog_previews.workspace_id",
                "character_catalog_previews.principal_id",
                "character_catalog_previews.preview_id",
            ],
            name="fk_cc_receipt_preview",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("jsonb_typeof(result) = 'object'", name="ck_cc_receipt_result"),
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("キャラクター台帳の migration は PostgreSQL 16 専用です。")
    # 0064が所有する表だけを、参照元から順に削除する。既存語彙表は対象外。
    op.drop_table("character_catalog_receipts")
    op.drop_table("character_catalog_previews")
    op.drop_table("character_catalog_memberships")
    op.drop_table("character_catalog_characters")
    op.drop_table("character_catalog_works")
