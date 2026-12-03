"""Allow durable Canvas Agent apply reservations.

Canvas Agent apply is a two-phase operation: a proposal is first reserved in
the durable store, then the Canvas revision and its receipt are reconciled.  A
process crash can therefore leave a proposal in the explicit ``applying``
state until a retry/recovery worker finishes the receipt transaction.  This
migration only widens the existing status check; it does not rewrite proposal
rows or add another source of truth.

The downgrade is deliberately fail-closed.  An ``applying`` proposal carries
an in-flight reservation whose outcome cannot be inferred safely by merely
restoring the old constraint.  Operators must reconcile those reservations
first, then the check can be narrowed back to the legacy three states.
"""

import sqlalchemy as sa
from alembic import context, op

revision: str = "0031_canvas_agent_apply_reservation"
down_revision: str | None = "0030_canvas_prompt_asset_media"
branch_labels: str | None = None
depends_on: str | None = None


_CONSTRAINT = "ck_assistant_proposal_status"
_TABLE = "assistant_edit_proposals"
_LEGACY_STATUS_SQL = "status IN ('proposed','applied','discarded')"
_APPLY_STATUS_SQL = "status IN ('proposed','applying','applied','discarded')"


def upgrade() -> None:
    """Replace the proposal status check with the reservation-aware check."""

    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(_CONSTRAINT, _TABLE, _APPLY_STATUS_SQL)


def downgrade() -> None:
    """Narrow the status check only when no reservation is in flight."""

    bind = op.get_bind()
    if bind is not None and not context.is_offline_mode() and bind.dialect.name == "postgresql":
        count = bind.execute(
            sa.text(
                "SELECT count(*) FROM assistant_edit_proposals "
                "WHERE status = 'applying'"
            )
        ).scalar_one()
        if count:
            raise RuntimeError(
                "refusing to downgrade Canvas Agent apply reservation "
                "while applying proposals exist"
            )

    op.drop_constraint(_CONSTRAINT, _TABLE, type_="check")
    op.create_check_constraint(_CONSTRAINT, _TABLE, _LEGACY_STATUS_SQL)
