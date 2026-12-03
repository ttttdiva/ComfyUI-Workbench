"""scope Assistant proposal idempotency by session

Revision ID: 0027_assistant_idempotency_scope
Revises: 0026_assistant_editing
"""

from alembic import op


revision = "0027_assistant_idempotency_scope"
down_revision = "0026_assistant_editing"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_constraint(
        "uq_assistant_proposal_idempotency",
        "assistant_edit_proposals",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_assistant_proposal_idempotency",
        "assistant_edit_proposals",
        ["principal_id", "workspace_id", "project_id", "session_id", "idempotency_key"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "uq_assistant_proposal_idempotency",
        "assistant_edit_proposals",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_assistant_proposal_idempotency",
        "assistant_edit_proposals",
        ["principal_id", "workspace_id", "project_id", "idempotency_key"],
    )
