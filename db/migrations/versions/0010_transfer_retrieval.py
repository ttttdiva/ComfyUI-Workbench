"""Durable External Handoff, Case Bundle and Retrieval projections.

The transfer/retrieval boundary is intentionally append-oriented.  Preview,
confirm, import and rollback receipts survive an API restart, while retrieval
and analytics rows are materialized projections that can be rebuilt from the
authoritative evaluation/output tables.  Every tenant-owned reference carries
``workspace_id`` and ``project_id`` in its foreign key; a bare opaque ID is
never sufficient to cross a scope.

Only canonical JSON metadata and SHA-256 digests are persisted.  This
revision has no columns for credentials, cookies, provider URLs, conversation
transcripts, local paths, raw graphs, or plaintext upload bytes.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0010_transfer_retrieval"
down_revision: str | None = "0009_auth_lifecycle"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Transfer/retrieval migrations require PostgreSQL 16")

    # External Handoff -----------------------------------------------------
    op.execute(
        """CREATE TABLE IF NOT EXISTS external_handoffs (
            id VARCHAR(64) PRIMARY KEY,
            preview_id VARCHAR(64),
            command_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            provider_kind VARCHAR(40) NOT NULL DEFAULT 'external',
            external_session_id VARCHAR(160),
            action VARCHAR(16) NOT NULL DEFAULT 'preview'
                CHECK (action IN ('preview','confirm','reject','rollback','return')),
            status VARCHAR(24) NOT NULL DEFAULT 'previewed'
                CHECK (status IN ('previewed','confirmed','rejected','return_pending','returned','rolled_back')),
            command_digest VARCHAR(64) NOT NULL CHECK (command_digest ~ '^[a-f0-9]{64}$'),
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            idempotency_key VARCHAR(256) NOT NULL,
            source_checksums_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            bundle_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            expires_at TIMESTAMPTZ,
            receipt_id VARCHAR(64),
            imported_asset_id VARCHAR(64),
            parent_receipt_id VARCHAR(64),
            reason VARCHAR(500),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, command_id)
                REFERENCES structured_commands(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, imported_asset_id)
                REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            CHECK (jsonb_typeof(source_checksums_json) = 'array' AND jsonb_array_length(source_checksums_json) BETWEEN 1 AND 64),
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (workspace_id, project_id, preview_id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS external_handoff_receipts (
            receipt_id VARCHAR(64) PRIMARY KEY,
            handoff_id VARCHAR(64) NOT NULL,
            command_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            action VARCHAR(16) NOT NULL CHECK (action IN ('confirm','reject','rollback')),
            status VARCHAR(24) NOT NULL CHECK (status IN ('confirmed','rejected','rolled_back')),
            command_digest VARCHAR(64) NOT NULL CHECK (command_digest ~ '^[a-f0-9]{64}$'),
            idempotency_key VARCHAR(256) NOT NULL,
            source_checksums_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            reason VARCHAR(500),
            imported_asset_id VARCHAR(64),
            parent_receipt_id VARCHAR(64),
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, handoff_id)
                REFERENCES external_handoffs(workspace_id, project_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, command_id)
                REFERENCES structured_commands(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, imported_asset_id)
                REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, parent_receipt_id)
                REFERENCES external_handoff_receipts(workspace_id, project_id, receipt_id) ON DELETE RESTRICT,
            CHECK (jsonb_typeof(source_checksums_json) = 'array' AND jsonb_array_length(source_checksums_json) BETWEEN 0 AND 64),
            UNIQUE (workspace_id, project_id, receipt_id),
            UNIQUE (principal_id, workspace_id, project_id, action, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS external_handoff_imports (
            import_id VARCHAR(64) PRIMARY KEY,
            receipt_id VARCHAR(64) NOT NULL,
            command_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            asset_id VARCHAR(64) NOT NULL,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            mime_type VARCHAR(100) NOT NULL,
            byte_size BIGINT NOT NULL CHECK (byte_size > 0),
            status VARCHAR(16) NOT NULL DEFAULT 'imported' CHECK (status IN ('imported','rolled_back')),
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            rolled_back_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, receipt_id)
                REFERENCES external_handoff_receipts(workspace_id, project_id, receipt_id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, command_id)
                REFERENCES structured_commands(workspace_id, project_id, id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, asset_id)
                REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, import_id),
            UNIQUE (principal_id, workspace_id, project_id, receipt_id, idempotency_key)
        )"""
    )

    # Case Bundle export/import -------------------------------------------
    op.execute(
        """CREATE TABLE IF NOT EXISTS case_bundles (
            bundle_id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            schema_version VARCHAR(8) NOT NULL DEFAULT '1.0' CHECK (schema_version = '1.0'),
            compatibility VARCHAR(128) NOT NULL DEFAULT 'generation-studio/case-bundle/1'
                CHECK (compatibility = 'generation-studio/case-bundle/1'),
            policy VARCHAR(20) NOT NULL CHECK (policy IN ('metadata_only','cas_bytes')),
            idempotency_key VARCHAR(256) NOT NULL,
            canonical_digest VARCHAR(64) NOT NULL CHECK (canonical_digest ~ '^[a-f0-9]{64}$'),
            entries_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            expires_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            CHECK (jsonb_typeof(entries_json) = 'array' AND jsonb_array_length(entries_json) BETWEEN 1 AND 64),
            UNIQUE (workspace_id, project_id, bundle_id),
            UNIQUE (workspace_id, project_id, bundle_id, principal_id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS case_bundle_entries (
            entry_id VARCHAR(64) PRIMARY KEY,
            bundle_id VARCHAR(64) NOT NULL,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            source_type VARCHAR(32) NOT NULL CHECK (source_type IN ('asset','output_version','identity_version','pattern_version')),
            source_ref_version_id VARCHAR(64) NOT NULL,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            role VARCHAR(80),
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            byte_size BIGINT CHECK (byte_size IS NULL OR byte_size BETWEEN 0 AND 2147483648),
            content_base64 TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, bundle_id)
                REFERENCES case_bundles(workspace_id, project_id, bundle_id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, bundle_id, principal_id)
                REFERENCES case_bundles(workspace_id, project_id, bundle_id, principal_id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, entry_id),
            UNIQUE (bundle_id, source_type, source_ref_version_id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS case_import_previews (
            preview_id VARCHAR(64) PRIMARY KEY,
            bundle_id VARCHAR(64) NOT NULL,
            source_workspace_id VARCHAR(64) NOT NULL,
            source_project_id VARCHAR(64) NOT NULL,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            target_principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            bundle_digest VARCHAR(64) NOT NULL CHECK (bundle_digest ~ '^[a-f0-9]{64}$'),
            operation_digest VARCHAR(64) NOT NULL CHECK (operation_digest ~ '^[a-f0-9]{64}$'),
            remap_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            entries_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            expires_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (source_workspace_id, source_project_id, bundle_id)
                REFERENCES case_bundles(workspace_id, project_id, bundle_id) ON DELETE RESTRICT,
            CHECK (jsonb_typeof(entries_json) = 'array' AND jsonb_array_length(entries_json) BETWEEN 1 AND 64),
            UNIQUE (workspace_id, project_id, preview_id),
            UNIQUE (target_principal_id, workspace_id, project_id, bundle_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS case_receipts (
            receipt_id VARCHAR(64) PRIMARY KEY,
            action VARCHAR(16) NOT NULL CHECK (action IN ('confirm','rollback')),
            status VARCHAR(20) NOT NULL CHECK (status IN ('confirmed','rolled_back')),
            bundle_id VARCHAR(64) NOT NULL,
            bundle_digest VARCHAR(64) NOT NULL CHECK (bundle_digest ~ '^[a-f0-9]{64}$'),
            operation_digest VARCHAR(64) NOT NULL CHECK (operation_digest ~ '^[a-f0-9]{64}$'),
            idempotency_key VARCHAR(256) NOT NULL,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            imported_record_ids_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            parent_receipt_id VARCHAR(64),
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, bundle_id)
                REFERENCES case_bundles(workspace_id, project_id, bundle_id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, parent_receipt_id)
                REFERENCES case_receipts(workspace_id, project_id, receipt_id) ON DELETE RESTRICT,
            CHECK (jsonb_typeof(imported_record_ids_json) = 'array' AND jsonb_array_length(imported_record_ids_json) BETWEEN 1 AND 64),
            UNIQUE (workspace_id, project_id, receipt_id),
            UNIQUE (principal_id, workspace_id, project_id, action, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS case_import_records (
            import_id VARCHAR(64) PRIMARY KEY,
            receipt_id VARCHAR(64) NOT NULL,
            bundle_id VARCHAR(64) NOT NULL,
            source_entry_id VARCHAR(64) NOT NULL,
            asset_id VARCHAR(64) NOT NULL,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            byte_size BIGINT CHECK (byte_size IS NULL OR byte_size BETWEEN 0 AND 2147483648),
            status VARCHAR(16) NOT NULL DEFAULT 'imported' CHECK (status IN ('imported','rolled_back')),
            rolled_back_at TIMESTAMPTZ,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, receipt_id)
                REFERENCES case_receipts(workspace_id, project_id, receipt_id) ON DELETE CASCADE,
            FOREIGN KEY (workspace_id, project_id, bundle_id)
                REFERENCES case_bundles(workspace_id, project_id, bundle_id) ON DELETE RESTRICT,
            FOREIGN KEY (workspace_id, project_id, asset_id)
                REFERENCES assets(workspace_id, project_id, id) ON DELETE RESTRICT,
            UNIQUE (workspace_id, project_id, import_id),
            UNIQUE (principal_id, workspace_id, project_id, receipt_id, source_entry_id)
        )"""
    )

    # Retrieval projection and analytics ---------------------------------
    op.execute(
        """CREATE TABLE IF NOT EXISTS retrieval_cases (
            case_id VARCHAR(64) PRIMARY KEY,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            evaluation_id VARCHAR(64),
            output_version_id VARCHAR(64),
            output_id VARCHAR(64),
            asset_id VARCHAR(64),
            run_id VARCHAR(64),
            manifest_id VARCHAR(64),
            decision VARCHAR(32),
            score DOUBLE PRECISION CHECK (score IS NULL OR score BETWEEN 0 AND 1),
            reason VARCHAR(500),
            dimensions_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            workflow_key VARCHAR(160),
            workflow_version VARCHAR(160),
            model_checksums_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            seed BIGINT,
            stage VARCHAR(80),
            pattern_id VARCHAR(64),
            identity_id VARCHAR(64),
            parameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            status VARCHAR(20) NOT NULL CHECK (status IN ('succeeded','failed','cancelled','quarantined')),
            stale BOOLEAN NOT NULL DEFAULT FALSE,
            deleted BOOLEAN NOT NULL DEFAULT FALSE,
            projection_version VARCHAR(32) NOT NULL DEFAULT 'retrieval.v1',
            projection_hash VARCHAR(64) NOT NULL CHECK (projection_hash ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, case_id),
            UNIQUE (workspace_id, project_id, evaluation_id)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS retrieval_rebuild_receipts (
            receipt_id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            projection_version VARCHAR(32) NOT NULL,
            projection_hash VARCHAR(64) NOT NULL CHECK (projection_hash ~ '^[a-f0-9]{64}$'),
            record_count BIGINT NOT NULL CHECK (record_count >= 0),
            ignored_stale_or_deleted BIGINT NOT NULL DEFAULT 0 CHECK (ignored_stale_or_deleted >= 0),
            as_of TIMESTAMPTZ NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, receipt_id),
            UNIQUE (principal_id, workspace_id, project_id, idempotency_key)
        )"""
    )
    op.execute(
        """CREATE TABLE IF NOT EXISTS analytics_rollups (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64),
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            definition_version VARCHAR(32) NOT NULL DEFAULT 'analytics.v1' CHECK (definition_version = 'analytics.v1'),
            accepted_denominator_definition VARCHAR(500) NOT NULL,
            query_digest VARCHAR(64) NOT NULL CHECK (query_digest ~ '^[a-f0-9]{64}$'),
            as_of TIMESTAMPTZ NOT NULL,
            group_by VARCHAR(24) NOT NULL CHECK (group_by IN ('overall','workflow','model','tag','dimension','parameter','stage','decision')),
            key VARCHAR(200) NOT NULL,
            case_count BIGINT NOT NULL DEFAULT 0 CHECK (case_count >= 0),
            success_count BIGINT NOT NULL DEFAULT 0 CHECK (success_count >= 0),
            failure_count BIGINT NOT NULL DEFAULT 0 CHECK (failure_count >= 0),
            cancelled_count BIGINT NOT NULL DEFAULT 0 CHECK (cancelled_count >= 0),
            quarantined_count BIGINT NOT NULL DEFAULT 0 CHECK (quarantined_count >= 0),
            accepted_count BIGINT NOT NULL DEFAULT 0 CHECK (accepted_count >= 0),
            accepted_denominator BIGINT NOT NULL DEFAULT 0 CHECK (accepted_denominator >= 0),
            acceptance_rate DOUBLE PRECISION CHECK (acceptance_rate IS NULL OR acceptance_rate BETWEEN 0 AND 1),
            average_score DOUBLE PRECISION CHECK (average_score IS NULL OR average_score BETWEEN 0 AND 1),
            decision_counts_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, query_digest, as_of, group_by, key)
        )"""
    )

    # Query paths are scope-first and keyset-friendly.  The unique indexes
    # above remain the idempotency authority; these support stable reads.
    for sql in (
        "CREATE INDEX IF NOT EXISTS ix_external_handoffs_scope_created ON external_handoffs (workspace_id, project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_external_handoff_receipts_target ON external_handoff_receipts (workspace_id, project_id, handoff_id, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_case_bundles_scope_created ON case_bundles (workspace_id, project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_case_import_previews_scope_created ON case_import_previews (workspace_id, project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_case_receipts_scope_created ON case_receipts (workspace_id, project_id, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_retrieval_cases_search ON retrieval_cases (workspace_id, project_id, created_at, case_id)",
        "CREATE INDEX IF NOT EXISTS ix_retrieval_cases_decision ON retrieval_cases (workspace_id, project_id, decision, created_at)",
        "CREATE INDEX IF NOT EXISTS ix_analytics_rollups_scope_asof ON analytics_rollups (workspace_id, project_id, as_of)",
    ):
        op.execute(sql)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Transfer/retrieval migrations require PostgreSQL 16")
    for table in (
        "analytics_rollups",
        "retrieval_rebuild_receipts",
        "retrieval_cases",
        "case_import_records",
        "case_receipts",
        "case_import_previews",
        "case_bundle_entries",
        "case_bundles",
        "external_handoff_imports",
        "external_handoff_receipts",
        "external_handoffs",
    ):
        op.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
