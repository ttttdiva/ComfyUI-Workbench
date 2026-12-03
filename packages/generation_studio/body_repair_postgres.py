from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sqlalchemy import text

from .body_repair import (
    BodyRepairCleanupPolicy,
    BodyRepairConflict,
    BodyRepairLease,
    BodyRepairNotFound,
    BodyRepairPerson,
    BodyRepairPlanSnapshot,
    BodyRepairStage,
    BodyRepairStatus,
    body_repair_cleanup_payload,
)
from .domain import (
    MembershipRole,
    ScopeContext,
    body_digest,
    opaque_id,
)


class PostgresBodyRepairStore:
    """Scoped durable Body Repair plan/preprocessing queue."""

    def __init__(
        self,
        session_factory: Any,
    ) -> None:
        self._session_factory = session_factory

    @staticmethod
    def _require_project(
        scope: ScopeContext,
    ) -> str:
        if scope.project_id is None:
            raise BodyRepairConflict(
                "Body Repair requires project scope"
            )
        return scope.project_id

    @classmethod
    def _require_write(
        cls,
        scope: ScopeContext,
    ) -> str:
        project_id = cls._require_project(scope)
        if (
            not scope.can_write()
            and scope.role != MembershipRole.WORKER
        ):
            raise BodyRepairConflict(
                "Body Repair requires write scope"
            )
        return project_id

    @classmethod
    def _require_worker(
        cls,
        scope: ScopeContext,
    ) -> str:
        project_id = cls._require_project(scope)
        if scope.role not in {
            MembershipRole.WORKER,
            MembershipRole.OWNER,
            MembershipRole.ADMIN,
        }:
            raise BodyRepairConflict(
                "Body Repair preprocessing requires "
                "worker/admin scope"
            )
        return project_id

    @staticmethod
    def _content_url(
        asset_id: str | None,
    ) -> str | None:
        if asset_id is None:
            return None
        return (
            f"/api/v1/assets/{asset_id}/content"
        )

    @classmethod
    def _snapshot(
        cls,
        row: Mapping[str, Any],
    ) -> BodyRepairPlanSnapshot:
        persons = tuple(
            BodyRepairPerson.model_validate(item)
            for item in (
                row.get("persons_json") or ()
            )
        )

        cleanup = (
            BodyRepairCleanupPolicy.model_validate(
                row.get("cleanup_json") or {}
            )
        )

        source_asset_id = str(
            row["source_asset_id"]
        )

        return BodyRepairPlanSnapshot(
            plan_id=str(row["id"]),
            status=BodyRepairStatus(
                str(row["status"])
            ),
            revision=int(row["revision"]),
            source_output_version_id=str(
                row["source_output_version_id"]
            ),
            source_output_id=str(
                row["source_output_id"]
            ),
            source_asset_id=source_asset_id,
            source_checksum=str(
                row["source_checksum"]
            ),
            source_content_url=(
                cls._content_url(
                    source_asset_id
                )
                or ""
            ),
            source_width=int(
                row["source_width"]
            ),
            source_height=int(
                row["source_height"]
            ),
            persons=persons,
            selected_person_index=
                row.get(
                    "selected_person_index"
                ),
            observed_mask_asset_id=
                row.get(
                    "observed_mask_asset_id"
                ),
            inferred_mask_asset_id=
                row.get(
                    "inferred_mask_asset_id"
                ),
            auto_mask_asset_id=
                row.get(
                    "auto_mask_asset_id"
                ),
            final_mask_asset_id=
                row.get(
                    "final_mask_asset_id"
                ),
            overlay_asset_id=
                row.get(
                    "overlay_asset_id"
                ),
            observed_mask_content_url=
                cls._content_url(
                    row.get(
                        "observed_mask_asset_id"
                    )
                ),
            inferred_mask_content_url=
                cls._content_url(
                    row.get(
                        "inferred_mask_asset_id"
                    )
                ),
            auto_mask_content_url=
                cls._content_url(
                    row.get(
                        "auto_mask_asset_id"
                    )
                ),
            final_mask_content_url=
                cls._content_url(
                    row.get(
                        "final_mask_asset_id"
                    )
                ),
            overlay_content_url=
                cls._content_url(
                    row.get(
                        "overlay_asset_id"
                    )
                ),
            repair_run_id=
                row.get("repair_run_id"),
            result_output_version_id=
                row.get(
                    "result_output_version_id"
                ),
            cleanup=cleanup,
            warnings=tuple(
                str(item)
                for item in (
                    row.get(
                        "warnings_json"
                    )
                    or ()
                )
            ),
            error_code=row.get("error_code"),
            error_message=
                row.get("error_message"),
        )

    async def create_plan(
        self,
        scope: ScopeContext,
        *,
        source: Mapping[str, Any],
        cleanup: BodyRepairCleanupPolicy,
        idempotency_key: str,
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_write(
            scope
        )

        cleanup_payload = body_repair_cleanup_payload(cleanup)
        canonical = {
            "source_output_version_id":
                source["output_version_id"],
            "source_output_id":
                source["output_id"],
            "source_asset_id":
                source["asset_id"],
            "source_checksum":
                source["checksum"],
            "source_width":
                int(source["width"]),
            "source_height":
                int(source["height"]),
            "cleanup": cleanup_payload,
        }
        digest = body_digest(canonical)

        async with self._session_factory() as session:
            async with session.begin():
                existing = (
                    await session.execute(
                        text(
                            """
                            SELECT *
                            FROM body_repair_plans
                            WHERE workspace_id = :workspace_id
                              AND project_id = :project_id
                              AND principal_id = :principal_id
                              AND create_idempotency_key = :idempotency_key
                            FOR UPDATE
                            """
                        ),
                        {
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "principal_id":
                                scope.principal_id,
                            "idempotency_key":
                                idempotency_key,
                        },
                    )
                ).mappings().first()

                if existing is not None:
                    if (
                        existing[
                            "create_request_digest"
                        ]
                        != digest
                    ):
                        existing_cleanup = (
                            existing.get("cleanup_json") or {}
                        )
                        if (
                            isinstance(existing_cleanup, Mapping)
                            and existing_cleanup.get(
                                "continuation_creation_artifact_pin"
                            ) is None
                        ):
                            legacy_canonical = dict(canonical)
                            legacy_canonical["cleanup"] = (
                                body_repair_cleanup_payload(
                                    cleanup_payload,
                                    omit_continuation_creation_artifact_pin=True,
                                )
                            )
                            if existing[
                                "create_request_digest"
                            ] == body_digest(legacy_canonical):
                                return self._snapshot(existing)
                        raise BodyRepairConflict(
                            "Body Repair "
                            "idempotency conflict"
                        )
                    return self._snapshot(
                        existing
                    )

                row = (
                    await session.execute(
                        text(
                            """
                            INSERT INTO body_repair_plans (
                                id,
                                workspace_id,
                                project_id,
                                principal_id,
                                source_output_version_id,
                                source_output_id,
                                source_asset_id,
                                source_checksum,
                                source_width,
                                source_height,
                                status,
                                revision,
                                cleanup_json,
                                create_idempotency_key,
                                create_request_digest
                            )
                            VALUES (
                                :id,
                                :workspace_id,
                                :project_id,
                                :principal_id,
                                :source_output_version_id,
                                :source_output_id,
                                :source_asset_id,
                                :source_checksum,
                                :source_width,
                                :source_height,
                                'detect_queued',
                                1,
                                CAST(:cleanup_json AS jsonb),
                                :idempotency_key,
                                :request_digest
                            )
                            RETURNING *
                            """
                        ),
                        {
                            "id": opaque_id("brp"),
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "principal_id":
                                scope.principal_id,
                            "source_output_version_id":
                                source[
                                    "output_version_id"
                                ],
                            "source_output_id":
                                source["output_id"],
                            "source_asset_id":
                                source["asset_id"],
                            "source_checksum":
                                source["checksum"],
                            "source_width":
                                int(source["width"]),
                            "source_height":
                                int(source["height"]),
                            "cleanup_json": json.dumps(
                                cleanup_payload,
                                separators=(",", ":"),
                            ),
                            "idempotency_key":
                                idempotency_key,
                            "request_digest":
                                digest,
                        },
                    )
                ).mappings().one()

                return self._snapshot(row)

    async def get_plan(
        self,
        scope: ScopeContext,
        plan_id: str,
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_project(
            scope
        )

        async with self._session_factory() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT *
                        FROM body_repair_plans
                        WHERE id = :id
                          AND workspace_id = :workspace_id
                          AND project_id = :project_id
                        """
                    ),
                    {
                        "id": plan_id,
                        "workspace_id":
                            scope.workspace_id,
                        "project_id":
                            project_id,
                    },
                )
            ).mappings().first()

        if row is None:
            raise BodyRepairNotFound(
                "Body Repair plan not found"
            )

        return self._snapshot(row)

    async def get_plan_by_idempotency(
        self,
        scope: ScopeContext,
        idempotency_key: str,
    ) -> BodyRepairPlanSnapshot:
        """Resolve a durable plan before its child Run id is available."""

        project_id = self._require_project(scope)
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    text(
                        """
                        SELECT *
                        FROM body_repair_plans
                        WHERE principal_id = :principal_id
                          AND workspace_id = :workspace_id
                          AND project_id = :project_id
                          AND create_idempotency_key = :idempotency_key
                        """
                    ),
                    {
                        "principal_id": scope.principal_id,
                        "workspace_id": scope.workspace_id,
                        "project_id": project_id,
                        "idempotency_key": idempotency_key,
                    },
                )
            ).mappings().first()
        if row is None:
            raise BodyRepairNotFound(
                "Body Repair plan not found"
            )
        return self._snapshot(row)

    async def cancel_plan(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        expected_revision: int | None = None,
    ) -> BodyRepairPlanSnapshot:
        """Persist cancellation as the existing failed terminal state."""

        project_id = self._require_write(scope)
        async with self._session_factory() as session:
            async with session.begin():
                current = (
                    await session.execute(
                        text(
                            """
                            SELECT *
                            FROM body_repair_plans
                            WHERE id = :id
                              AND workspace_id = :workspace_id
                              AND project_id = :project_id
                            FOR UPDATE
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id": scope.workspace_id,
                            "project_id": project_id,
                        },
                    )
                ).mappings().first()
                if current is None:
                    raise BodyRepairNotFound(
                        "Body Repair plan not found"
                    )
                current_status = BodyRepairStatus(str(current["status"]))
                if current_status in {
                    BodyRepairStatus.COMPLETED,
                    BodyRepairStatus.FAILED,
                }:
                    return self._snapshot(current)
                if (
                    expected_revision is not None
                    and int(current["revision"]) != expected_revision
                ):
                    raise BodyRepairConflict(
                        "Body Repair plan revision changed"
                    )
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET status = 'failed',
                                revision = revision + 1,
                                error_code = 'cancelled',
                                error_message = 'Body Repair cancelled by user',
                                lease_owner = NULL,
                                lease_expires_at = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id = :workspace_id
                              AND project_id = :project_id
                            RETURNING *
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id": scope.workspace_id,
                            "project_id": project_id,
                        },
                    )
                ).mappings().one()
                return self._snapshot(row)

    async def claim_next(
        self,
        scope: ScopeContext,
        *,
        worker_id: str,
        lease_seconds: int = 60,
    ) -> BodyRepairLease | None:
        project_id = self._require_worker(
            scope
        )

        if not 10 <= lease_seconds <= 600:
            raise ValueError(
                "Body Repair lease duration is invalid"
            )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            WITH candidate AS (
                                SELECT id
                                FROM body_repair_plans
                                WHERE workspace_id = :workspace_id
                                  AND project_id = :project_id
                                  AND (
                                      status IN (
                                          'detect_queued',
                                          'analyze_queued'
                                      )
                                      OR (
                                          status IN (
                                              'detecting',
                                              'analyzing'
                                          )
                                          AND lease_expires_at
                                              IS NOT NULL
                                          AND lease_expires_at
                                              <= now()
                                      )
                                  )
                                ORDER BY created_at ASC, id ASC
                                FOR UPDATE SKIP LOCKED
                                LIMIT 1
                            )
                            UPDATE body_repair_plans AS plan
                            SET
                                status = CASE
                                    WHEN plan.status IN (
                                        'detect_queued',
                                        'detecting'
                                    )
                                    THEN 'detecting'
                                    ELSE 'analyzing'
                                END,
                                lease_owner = :worker_id,
                                lease_expires_at =
                                    now()
                                    + (
                                        :lease_seconds
                                        * interval '1 second'
                                    ),
                                fencing_token =
                                    fencing_token + 1,
                                attempt = attempt + 1,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            FROM candidate
                            WHERE plan.id = candidate.id
                            RETURNING plan.*
                            """
                        ),
                        {
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "worker_id":
                                worker_id,
                            "lease_seconds":
                                lease_seconds,
                        },
                    )
                ).mappings().first()

        if row is None:
            return None

        stage = (
            BodyRepairStage.DETECT
            if row["status"] == "detecting"
            else BodyRepairStage.ANALYZE
        )

        return BodyRepairLease(
            plan_id=str(row["id"]),
            stage=stage,
            worker_id=worker_id,
            fencing_token=int(
                row["fencing_token"]
            ),
        )

    async def heartbeat(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        lease_seconds: int = 60,
    ) -> None:
        project_id = self._require_worker(
            scope
        )

        if not 10 <= lease_seconds <= 600:
            raise ValueError(
                "Body Repair lease duration is invalid"
            )

        expected_status = (
            "detecting"
            if lease.stage
            == BodyRepairStage.DETECT
            else "analyzing"
        )

        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    text(
                        """
                        UPDATE body_repair_plans
                        SET
                            lease_expires_at =
                                now()
                                + (
                                    :lease_seconds
                                    * interval '1 second'
                                ),
                            updated_at = now()
                        WHERE id = :id
                          AND workspace_id = :workspace_id
                          AND project_id = :project_id
                          AND status = :expected_status
                          AND lease_owner = :worker_id
                          AND fencing_token = :fencing_token
                          AND lease_expires_at IS NOT NULL
                          AND lease_expires_at > now()
                        """
                    ),
                    {
                        "id": lease.plan_id,
                        "workspace_id":
                            scope.workspace_id,
                        "project_id":
                            project_id,
                        "expected_status":
                            expected_status,
                        "worker_id":
                            lease.worker_id,
                        "fencing_token":
                            lease.fencing_token,
                        "lease_seconds":
                            lease_seconds,
                    },
                )

                if result.rowcount != 1:
                    raise BodyRepairConflict(
                        "Body Repair lease was lost"
                    )

    async def complete_detect(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        persons: tuple[BodyRepairPerson, ...],
        detect_model: Mapping[str, Any],
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_worker(
            scope
        )

        if lease.stage != BodyRepairStage.DETECT:
            raise BodyRepairConflict(
                "wrong Body Repair lease stage"
            )
        if not persons:
            raise ValueError(
                "no_person_detected"
            )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'awaiting_target',
                                persons_json =
                                    CAST(:persons_json AS jsonb),
                                detect_model_json =
                                    CAST(:model_json AS jsonb),
                                selected_person_index = NULL,
                                observed_mask_asset_id = NULL,
                                inferred_mask_asset_id = NULL,
                                auto_mask_asset_id = NULL,
                                final_mask_asset_id = NULL,
                                overlay_asset_id = NULL,
                                warnings_json = '[]'::jsonb,
                                revision = revision + 1,
                                lease_owner = NULL,
                                lease_expires_at = NULL,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id = :workspace_id
                              AND project_id = :project_id
                              AND status = 'detecting'
                              AND lease_owner = :worker_id
                              AND fencing_token = :fencing_token
                              AND lease_expires_at IS NOT NULL
                              AND lease_expires_at > now()
                            RETURNING *
                            """
                        ),
                        {
                            "id": lease.plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "worker_id":
                                lease.worker_id,
                            "fencing_token":
                                lease.fencing_token,
                            "persons_json":
                                json.dumps(
                                    [
                                        item.model_dump(
                                            mode="json"
                                        )
                                        for item
                                        in persons
                                    ],
                                    separators=(
                                        ",",
                                        ":",
                                    ),
                                ),
                            "model_json":
                                json.dumps(
                                    dict(
                                        detect_model
                                    ),
                                    separators=(
                                        ",",
                                        ":",
                                    ),
                                ),
                        },
                    )
                ).mappings().first()

        if row is None:
            raise BodyRepairConflict(
                "Body Repair detection lease "
                "was lost"
            )

        return self._snapshot(row)

    async def select_target(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        person_index: int,
        expected_revision: int,
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_write(
            scope
        )

        async with self._session_factory() as session:
            async with session.begin():
                locked = (
                    await session.execute(
                        text(
                            """
                            SELECT *
                            FROM body_repair_plans
                            WHERE id = :id
                              AND workspace_id = :workspace_id
                              AND project_id = :project_id
                              AND revision = :expected_revision
                              AND status IN (
                                  'awaiting_target',
                                  'ready'
                              )
                            FOR UPDATE
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "expected_revision":
                                expected_revision,
                        },
                    )
                ).mappings().first()

                if locked is None:
                    existing = (
                        await session.execute(
                            text(
                                """
                                SELECT 1
                                FROM body_repair_plans
                                WHERE id = :id
                                  AND workspace_id =
                                      :workspace_id
                                  AND project_id =
                                      :project_id
                                """
                            ),
                            {
                                "id": plan_id,
                                "workspace_id":
                                    scope.workspace_id,
                                "project_id":
                                    project_id,
                            },
                        )
                    ).first()

                    if existing is None:
                        raise BodyRepairNotFound(
                            "Body Repair plan "
                            "not found"
                        )

                    raise BodyRepairConflict(
                        "Body Repair plan changed "
                        "before target selection"
                    )

                persons = tuple(
                    BodyRepairPerson.model_validate(
                        item
                    )
                    for item in (
                        locked[
                            "persons_json"
                        ]
                        or ()
                    )
                )

                person = next(
                    (
                        item
                        for item in persons
                        if item.person_index
                        == person_index
                    ),
                    None,
                )
                if person is None:
                    raise BodyRepairConflict(
                        "target person is "
                        "not available"
                    )

                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'analyze_queued',
                                selected_person_index =
                                    :person_index,
                                observed_mask_asset_id =
                                    :observed_mask_asset_id,
                                inferred_mask_asset_id = NULL,
                                auto_mask_asset_id = NULL,
                                final_mask_asset_id = NULL,
                                overlay_asset_id = NULL,
                                analyze_model_json =
                                    '{}'::jsonb,
                                warnings_json = '[]'::jsonb,
                                revision = revision + 1,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND revision =
                                  :expected_revision
                              AND status IN (
                                  'awaiting_target',
                                  'ready'
                              )
                            RETURNING *
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "expected_revision":
                                expected_revision,
                            "person_index":
                                person_index,
                            "observed_mask_asset_id":
                                person.mask_asset_id,
                        },
                    )
                ).mappings().first()

                if row is None:
                    raise BodyRepairConflict(
                        "Body Repair plan changed "
                        "before target selection"
                    )

                return self._snapshot(row)

    async def complete_analysis(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        inferred_mask_asset_id: str,
        auto_mask_asset_id: str,
        final_mask_asset_id: str | None,
        overlay_asset_id: str,
        analyze_model: Mapping[str, Any],
        warnings: tuple[str, ...],
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_worker(
            scope
        )

        if lease.stage != BodyRepairStage.ANALYZE:
            raise BodyRepairConflict(
                "wrong Body Repair lease stage"
            )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'ready',
                                inferred_mask_asset_id =
                                    :inferred_mask_asset_id,
                                auto_mask_asset_id =
                                    :auto_mask_asset_id,
                                final_mask_asset_id =
                                    :final_mask_asset_id,
                                overlay_asset_id =
                                    :overlay_asset_id,
                                analyze_model_json =
                                    CAST(:model_json AS jsonb),
                                warnings_json =
                                    CAST(:warnings_json AS jsonb),
                                revision = revision + 1,
                                lease_owner = NULL,
                                lease_expires_at = NULL,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id = :workspace_id
                              AND project_id = :project_id
                              AND status = 'analyzing'
                              AND lease_owner = :worker_id
                              AND fencing_token = :fencing_token
                              AND lease_expires_at IS NOT NULL
                              AND lease_expires_at > now()
                            RETURNING *
                            """
                        ),
                        {
                            "id": lease.plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "worker_id":
                                lease.worker_id,
                            "fencing_token":
                                lease.fencing_token,
                            "inferred_mask_asset_id":
                                inferred_mask_asset_id,
                            "auto_mask_asset_id":
                                auto_mask_asset_id,
                            "final_mask_asset_id":
                                final_mask_asset_id,
                            "overlay_asset_id":
                                overlay_asset_id,
                            "model_json":
                                json.dumps(
                                    dict(
                                        analyze_model
                                    ),
                                    separators=(
                                        ",",
                                        ":",
                                    ),
                                ),
                            "warnings_json":
                                json.dumps(
                                    list(warnings),
                                    separators=(
                                        ",",
                                        ":",
                                    ),
                                ),
                        },
                    )
                ).mappings().first()

        if row is None:
            raise BodyRepairConflict(
                "Body Repair analysis lease "
                "was lost"
            )

        return self._snapshot(row)

    async def set_final_mask(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        mask_asset_id: str,
        expected_revision: int,
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_write(
            scope
        )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                final_mask_asset_id =
                                    :mask_asset_id,
                                revision =
                                    revision + 1,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND status = 'ready'
                              AND revision =
                                  :expected_revision
                            RETURNING *
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "mask_asset_id":
                                mask_asset_id,
                            "expected_revision":
                                expected_revision,
                        },
                    )
                ).mappings().first()

        if row is None:
            raise BodyRepairConflict(
                "Body Repair plan changed "
                "before mask update"
            )

        return self._snapshot(row)

    async def link_generation(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        expected_revision: int,
        generation: Mapping[str, Any],
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_write(
            scope
        )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'generating',
                                repair_run_id = :run_id,
                                generation_json =
                                    CAST(
                                        :generation_json
                                        AS jsonb
                                    ),
                                revision =
                                    revision + 1,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND status = 'ready'
                              AND revision =
                                  :expected_revision
                              AND final_mask_asset_id
                                  IS NOT NULL
                            RETURNING *
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "run_id": run_id,
                            "expected_revision":
                                expected_revision,
                            "generation_json":
                                json.dumps(
                                    dict(generation),
                                    separators=(
                                        ",",
                                        ":",
                                    ),
                                ),
                        },
                    )
                ).mappings().first()

        if row is None:
            raise BodyRepairConflict(
                "Body Repair plan changed "
                "before generation"
            )

        return self._snapshot(row)

    async def mark_completed(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        output_version_id: str,
    ) -> None:
        project_id = self._require_write(
            scope
        )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'completed',
                                result_output_version_id =
                                    :output_version_id,
                                revision =
                                    revision + 1,
                                error_code = NULL,
                                error_message = NULL,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND repair_run_id =
                                  :run_id
                              AND status =
                                  'generating'
                            RETURNING id
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "run_id": run_id,
                            "output_version_id":
                                output_version_id,
                        },
                    )
                ).first()

                if row is not None:
                    return

                existing = (
                    await session.execute(
                        text(
                            """
                            SELECT 1
                            FROM body_repair_plans
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND repair_run_id =
                                  :run_id
                              AND status =
                                  'completed'
                              AND result_output_version_id =
                                  :output_version_id
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "run_id": run_id,
                            "output_version_id":
                                output_version_id,
                        },
                    )
                ).first()

                if existing is None:
                    raise BodyRepairConflict(
                        "Body Repair completion "
                        "state changed"
                    )

    async def mark_generation_failed(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        code: str,
        message: str,
    ) -> None:
        project_id = self._require_write(
            scope
        )

        async with self._session_factory() as session:
            async with session.begin():
                row = (
                    await session.execute(
                        text(
                            """
                            UPDATE body_repair_plans
                            SET
                                status = 'failed',
                                error_code = :code,
                                error_message = :message,
                                revision =
                                    revision + 1,
                                updated_at = now()
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND repair_run_id =
                                  :run_id
                              AND status =
                                  'generating'
                            RETURNING id
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "run_id": run_id,
                            "code":
                                str(code)[:80],
                            "message":
                                str(message)[:320],
                        },
                    )
                ).first()

                if row is not None:
                    return

                existing = (
                    await session.execute(
                        text(
                            """
                            SELECT 1
                            FROM body_repair_plans
                            WHERE id = :id
                              AND workspace_id =
                                  :workspace_id
                              AND project_id =
                                  :project_id
                              AND repair_run_id =
                                  :run_id
                              AND status = 'failed'
                            """
                        ),
                        {
                            "id": plan_id,
                            "workspace_id":
                                scope.workspace_id,
                            "project_id":
                                project_id,
                            "run_id": run_id,
                        },
                    )
                ).first()

                if existing is None:
                    raise BodyRepairConflict(
                        "Body Repair failure "
                        "state changed"
                    )

    async def fail_claim(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        code: str,
        message: str,
    ) -> None:
        project_id = self._require_worker(
            scope
        )

        expected_status = (
            "detecting"
            if lease.stage
            == BodyRepairStage.DETECT
            else "analyzing"
        )

        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(
                    text(
                        """
                        UPDATE body_repair_plans
                        SET
                            status = 'failed',
                            error_code = :code,
                            error_message = :message,
                            revision = revision + 1,
                            lease_owner = NULL,
                            lease_expires_at = NULL,
                            updated_at = now()
                        WHERE id = :id
                          AND workspace_id =
                              :workspace_id
                          AND project_id =
                              :project_id
                          AND status =
                              :expected_status
                          AND lease_owner =
                              :worker_id
                          AND fencing_token =
                              :fencing_token
                          AND lease_expires_at
                              IS NOT NULL
                          AND lease_expires_at
                              > now()
                        """
                    ),
                    {
                        "id": lease.plan_id,
                        "workspace_id":
                            scope.workspace_id,
                        "project_id":
                            project_id,
                        "expected_status":
                            expected_status,
                        "worker_id":
                            lease.worker_id,
                        "fencing_token":
                            lease.fencing_token,
                        "code":
                            str(code)[:80],
                        "message":
                            str(message)[:320],
                    },
                )

                if result.rowcount != 1:
                    raise BodyRepairConflict(
                        "Body Repair lease was lost"
                    )


__all__ = [
    "PostgresBodyRepairStore",
]
