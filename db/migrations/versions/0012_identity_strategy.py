"""Identity Strategy Profile and scoped Character Identity checksums.

The profile is a semantic, versioned compatibility/calibration record.  It
does not contain raw workflow graphs, provider credentials, filesystem paths,
or arbitrary commands.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0012_identity_strategy"
down_revision: str | None = "0011_video_studio"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Identity Strategy migrations require PostgreSQL 16")

    # Existing development rows may predate this feature.  A zero checksum is
    # accepted only as a migration placeholder; the ORM recomputes it on
    # hydration and all newly-created rows carry a canonical SHA-256 value.
    op.execute("ALTER TABLE character_identity_versions ADD COLUMN IF NOT EXISTS strategy_profile_id VARCHAR(64)")
    op.execute("ALTER TABLE character_identity_versions ADD COLUMN IF NOT EXISTS checksum VARCHAR(64) NOT NULL DEFAULT repeat('0', 64)")

    op.execute(
        """CREATE TABLE IF NOT EXISTS identity_strategy_profiles (
            id VARCHAR(64) PRIMARY KEY,
            identity_version_id VARCHAR(64) NOT NULL,
            version INTEGER NOT NULL CHECK (version >= 1),
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            adapter_id VARCHAR(120) NOT NULL,
            model_id VARCHAR(160) NOT NULL,
            workflow_version_id VARCHAR(64) NOT NULL,
            compatibility_status VARCHAR(24) NOT NULL DEFAULT 'unverified'
                CHECK (compatibility_status IN ('unverified','verified','incompatible','blocked')),
            compatibility_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            reference_strength DOUBLE PRECISION NOT NULL DEFAULT 1
                CHECK (reference_strength >= 0 AND reference_strength <= 1),
            slot_assignments_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            calibration_status VARCHAR(24) NOT NULL DEFAULT 'unverified'
                CHECK (calibration_status IN ('unverified','pending','verified','failed','blocked')),
            calibration_results_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            prompt TEXT NOT NULL DEFAULT '',
            negative_prompt TEXT NOT NULL DEFAULT '',
            lora_asset_id VARCHAR(64),
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            immutable BOOLEAN NOT NULL DEFAULT TRUE CHECK (immutable = TRUE),
            calibrated_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, identity_version_id)
                REFERENCES character_identity_versions(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, workflow_version_id)
                REFERENCES workflow_versions(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, lora_asset_id)
                REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (workspace_id, project_id, identity_version_id, version)
        )"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Identity Strategy migrations require PostgreSQL 16")
    op.execute("DROP TABLE IF EXISTS identity_strategy_profiles")
    op.execute("ALTER TABLE character_identity_versions DROP COLUMN IF EXISTS strategy_profile_id")
    op.execute("ALTER TABLE character_identity_versions DROP COLUMN IF EXISTS checksum")
