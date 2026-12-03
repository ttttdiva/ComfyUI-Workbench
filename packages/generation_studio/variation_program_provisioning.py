"""Server-owned Prompt Program/Schema provisioning.

Builtins are installed by the API lifecycle, never by a browser POST.  The
operation is idempotent and concurrency-safe: an advisory transaction lock
serializes startup workers for a scope, then an existing canonical identity is
verified byte-for-byte (checksum + definition) before returning a no-op.  Any
identity collision or divergence fails closed instead of silently rewriting a
user row.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, text

from .domain import MembershipRole, ScopeContext, ScopeViolation
from .variation_program import (
    PromptProgramRevision,
    PromptSchemaRevision,
    builtin_direct_compose_program_revision,
    builtin_prompt_schema_revision,
)

DIRECT_COMPOSE_PROGRAM_ID = "vpg_direct_compose"
DIRECT_COMPOSE_PROGRAM_REVISION_ID = "vpgr_direct_compose_v1"
DEFAULT_PROMPT_SCHEMA_ID = "vps_default"
DEFAULT_PROMPT_SCHEMA_REVISION_ID = "vpsr_default_v1"

# These literals are retained only as compatibility identities for rows
# already provisioned by <=93d430d4. New project scopes must not reuse them:
# the 0023 tables use global PKs even though all reads are project-scoped.
DIRECT_COMPOSE_PROGRAM_BUILTIN_KEY = "direct-compose-program"
DEFAULT_PROMPT_SCHEMA_BUILTIN_KEY = "default-prompt-schema"

# Compatibility names used by deployment scripts and early design notes.
BUILTIN_DIRECT_COMPOSE_PROGRAM_ID = DIRECT_COMPOSE_PROGRAM_ID
BUILTIN_DIRECT_COMPOSE_PROGRAM_REVISION_ID = DIRECT_COMPOSE_PROGRAM_REVISION_ID
BUILTIN_PROMPT_SCHEMA_ID = DEFAULT_PROMPT_SCHEMA_ID
BUILTIN_PROMPT_SCHEMA_REVISION_ID = DEFAULT_PROMPT_SCHEMA_REVISION_ID


class BuiltinProvisioningError(RuntimeError):
    """Canonical server-owned identity is missing, colliding, or divergent."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _scoped_digest(
    workspace_id: str,
    project_id: str,
    builtin_key: str,
) -> str:
    return hashlib.sha256(
        (
            "generation-studio:prompt-builtin:v1:"
            f"{workspace_id}:{project_id}:{builtin_key}"
        ).encode()
    ).hexdigest()[:32]


def scoped_builtin_prompt_ids(
    workspace_id: str,
    project_id: str,
) -> dict[str, str]:
    """Return stable, globally unique IDs for one project scope.

    The display label/program kind remains the builtin identity presented to
    users. These IDs are persistence identities only.
    """

    program_digest = _scoped_digest(
        workspace_id,
        project_id,
        DIRECT_COMPOSE_PROGRAM_BUILTIN_KEY,
    )
    schema_digest = _scoped_digest(
        workspace_id,
        project_id,
        DEFAULT_PROMPT_SCHEMA_BUILTIN_KEY,
    )
    return {
        "program_id": f"vpg_dc_{program_digest}",
        "program_revision_id": f"vpgr_dc_{program_digest}",
        "schema_id": f"vps_default_{schema_digest}",
        "schema_revision_id": f"vpsr_default_{schema_digest}",
    }


def _scope_values(
    scope: ScopeContext | Mapping[str, Any] | None,
    *,
    workspace_id: str | None,
    project_id: str | None,
    principal_id: str | None,
) -> tuple[str, str, str]:
    if scope is not None:
        if isinstance(scope, ScopeContext):
            workspace_id = scope.workspace_id
            project_id = scope.project_id
            principal_id = scope.principal_id
        elif isinstance(scope, Mapping):
            workspace_id = scope.get("workspace_id", workspace_id)
            project_id = scope.get("project_id", project_id)
            principal_id = scope.get("principal_id", principal_id)
        else:
            workspace_id = getattr(scope, "workspace_id", workspace_id)
            project_id = getattr(scope, "project_id", project_id)
            principal_id = getattr(scope, "principal_id", principal_id)
    if not workspace_id or not project_id or not principal_id:
        raise ScopeViolation("Prompt Program provisioning requires workspace, project, and principal scope")
    values = (str(workspace_id), str(project_id), str(principal_id))
    for value, prefix, label in zip(values, ("wsp", "prj", "prn"), ("workspace", "project", "principal"), strict=True):
        if re.fullmatch(rf"{prefix}_[A-Za-z0-9_-]{{8,160}}", value) is None:
            raise ScopeViolation(f"{label} identifier is invalid")
    return values


def _definition_for_program(revision: PromptProgramRevision) -> dict[str, Any]:
    # ``definition_json`` contains only the public immutable input; database
    # identity, scope, and timestamps remain columns on the revision row.
    return {
        key: value
        for key, value in revision.model_dump(mode="json").items()
        if key
        not in {
            "prompt_program_revision_id",
            "prompt_program_id",
            "workspace_id",
            "project_id",
            "revision",
            "checksum",
            "immutable",
            "created_by_principal_id",
            "created_at",
        }
    }


def _definition_for_schema(revision: PromptSchemaRevision) -> dict[str, Any]:
    return {
        key: value
        for key, value in revision.model_dump(mode="json").items()
        if key
        not in {
            "prompt_schema_revision_id",
            "prompt_schema_id",
            "workspace_id",
            "project_id",
            "revision",
            "checksum",
            "immutable",
            "created_by_principal_id",
            "created_at",
        }
    }


def _row_map(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return copy.deepcopy(dict(row))
    try:
        return {column.name: getattr(row, column.name) for column in row.__table__.columns}
    except Exception:
        return dict(getattr(row, "__dict__", {}))


def _field(row: Any, name: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


async def _advisory_lock(session: Any, workspace_id: str, project_id: str) -> None:
    """Serialize startup provisioners for a tenant without a global lock."""

    bind = None
    try:
        bind = session.get_bind()
    except Exception:
        bind = getattr(session, "bind", None)
    dialect = getattr(bind, "dialect", None)
    if getattr(dialect, "name", None) != "postgresql":
        # Unit/fake sessions may not expose a dialect.  PostgreSQL production
        # always takes the advisory lock; non-Postgres is rejected by the
        # migration and therefore never becomes a durable runtime path.
        return
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
        {"lock_key": f"generation-studio:prompt-builtins:{workspace_id}:{project_id}"},
    )


async def _legacy_pair_is_owned_by_scope(
    session: Any,
    *,
    kind: str,
    workspace_id: str,
    project_id: str,
) -> bool:
    """Return True only when this exact scope already owns a legacy builtin.

    A legacy identity owned by another project is deliberately ignored: the
    caller will allocate the deterministic scoped identity instead. A partial
    legacy row in this scope is returned as legacy so `_provision_one` fails
    closed rather than silently allocating a replacement.
    """

    from .models import (
        VariationPromptProgramRecord,
        VariationPromptProgramRevisionRecord,
        VariationPromptSchemaRecord,
        VariationPromptSchemaRevisionRecord,
    )

    if kind == "program":
        stable_cls = VariationPromptProgramRecord
        revision_cls = VariationPromptProgramRevisionRecord
        stable_id = DIRECT_COMPOSE_PROGRAM_ID
        revision_id = DIRECT_COMPOSE_PROGRAM_REVISION_ID
    else:
        stable_cls = VariationPromptSchemaRecord
        revision_cls = VariationPromptSchemaRevisionRecord
        stable_id = DEFAULT_PROMPT_SCHEMA_ID
        revision_id = DEFAULT_PROMPT_SCHEMA_REVISION_ID

    stable = await session.scalar(
        select(stable_cls).where(stable_cls.id == stable_id)
    )
    revision = await session.scalar(
        select(revision_cls).where(revision_cls.id == revision_id)
    )

    stable_here = bool(
        stable is not None
        and _field(stable, "workspace_id") == workspace_id
        and _field(stable, "project_id") == project_id
    )
    revision_here = bool(
        revision is not None
        and _field(revision, "workspace_id") == workspace_id
        and _field(revision, "project_id") == project_id
    )
    return stable_here or revision_here


async def _resolve_builtin_ids(
    session: Any,
    *,
    workspace_id: str,
    project_id: str,
    program_id: str | None,
    program_revision_id: str | None,
    schema_id: str | None,
    schema_revision_id: str | None,
) -> dict[str, str]:
    """Resolve explicit, legacy-compatible, or scoped builtin identities."""

    scoped = scoped_builtin_prompt_ids(workspace_id, project_id)

    if program_id is not None or program_revision_id is not None:
        resolved_program_id = program_id or DIRECT_COMPOSE_PROGRAM_ID
        resolved_program_revision_id = (
            program_revision_id or DIRECT_COMPOSE_PROGRAM_REVISION_ID
        )
    elif await _legacy_pair_is_owned_by_scope(
        session,
        kind="program",
        workspace_id=workspace_id,
        project_id=project_id,
    ):
        resolved_program_id = DIRECT_COMPOSE_PROGRAM_ID
        resolved_program_revision_id = DIRECT_COMPOSE_PROGRAM_REVISION_ID
    else:
        resolved_program_id = scoped["program_id"]
        resolved_program_revision_id = scoped["program_revision_id"]

    if schema_id is not None or schema_revision_id is not None:
        resolved_schema_id = schema_id or DEFAULT_PROMPT_SCHEMA_ID
        resolved_schema_revision_id = (
            schema_revision_id or DEFAULT_PROMPT_SCHEMA_REVISION_ID
        )
    elif await _legacy_pair_is_owned_by_scope(
        session,
        kind="schema",
        workspace_id=workspace_id,
        project_id=project_id,
    ):
        resolved_schema_id = DEFAULT_PROMPT_SCHEMA_ID
        resolved_schema_revision_id = DEFAULT_PROMPT_SCHEMA_REVISION_ID
    else:
        resolved_schema_id = scoped["schema_id"]
        resolved_schema_revision_id = scoped["schema_revision_id"]

    return {
        "program_id": resolved_program_id,
        "program_revision_id": resolved_program_revision_id,
        "schema_id": resolved_schema_id,
        "schema_revision_id": resolved_schema_revision_id,
    }


async def _provision_one(
    session: Any,
    *,
    kind: str,
    workspace_id: str,
    project_id: str,
    principal_id: str,
    stable_id: str,
    revision_id: str,
    label: str,
    definition: Mapping[str, Any],
    checksum: str,
) -> dict[str, Any]:
    from .models import (
        VariationPromptProgramRecord,
        VariationPromptProgramRevisionRecord,
        VariationPromptSchemaRecord,
        VariationPromptSchemaRevisionRecord,
    )

    if kind == "program":
        stable_cls = VariationPromptProgramRecord
        revision_cls = VariationPromptProgramRevisionRecord
        parent_key = "program_id"
    else:
        stable_cls = VariationPromptSchemaRecord
        revision_cls = VariationPromptSchemaRevisionRecord
        parent_key = "schema_id"

    stable = await session.scalar(select(stable_cls).where(stable_cls.id == stable_id))
    revision = await session.scalar(select(revision_cls).where(revision_cls.id == revision_id))
    if stable is not None:
        # IDs are global primary keys even though every query is scope-bound.
        # A row in another tenant or a user-owned row at the canonical identity
        # is a collision, not an invitation to overwrite it.
        if _field(stable, "workspace_id") != workspace_id or _field(stable, "project_id") != project_id:
            raise BuiltinProvisioningError(f"builtin {kind} identity is owned by another scope")
        if _field(stable, "status") != "active" or _field(stable, "latest_revision_id") != revision_id:
            raise BuiltinProvisioningError(f"builtin {kind} identity diverges from the canonical revision")
    if revision is not None:
        if _field(revision, "workspace_id") != workspace_id or _field(revision, "project_id") != project_id:
            raise BuiltinProvisioningError(f"builtin {kind} revision identity is owned by another scope")
        if _field(revision, parent_key) != stable_id:
            raise BuiltinProvisioningError(f"builtin {kind} revision points at another identity")
        persisted_definition = _field(revision, "definition_json") or {}
        if str(_field(revision, "checksum")) != checksum or _canonical_json(persisted_definition) != _canonical_json(definition):
            raise BuiltinProvisioningError(f"builtin {kind} canonical checksum diverges")
        if stable is None:
            raise BuiltinProvisioningError(f"builtin {kind} revision exists without its stable identity")
    if stable is not None and revision is None:
        raise BuiltinProvisioningError(f"builtin {kind} stable identity has no canonical revision")
    if stable is not None:
        return {
            "id": stable_id,
            "revision_id": revision_id,
            "revision": 1,
            "checksum": checksum,
            "created": False,
            "status": "active",
        }

    now = datetime.now(UTC)
    stable_values = {
        "id": stable_id,
        "workspace_id": workspace_id,
        "project_id": project_id,
        "label": label,
        "status": "active",
        "latest_revision_id": revision_id,
        "created_by_principal_id": principal_id,
        "created_at": now,
        "updated_at": now,
    }
    revision_values = {
        "id": revision_id,
        "workspace_id": workspace_id,
        "project_id": project_id,
        parent_key: stable_id,
        "revision": 1,
        "definition_json": copy.deepcopy(dict(definition)),
        "checksum": checksum,
        "immutable": True,
        "created_by_principal_id": principal_id,
        "created_at": now,
    }
    session.add(stable_cls(**stable_values))
    session.add(revision_cls(**revision_values))
    await session.flush()
    return {
        "id": stable_id,
        "revision_id": revision_id,
        "revision": 1,
        "checksum": checksum,
        "created": True,
        "status": "active",
    }


async def _provision_starter_components(session: Any, workspace_id: str, project_id: str, principal_id: str) -> int:
    """既存の名前空間は編集済み・archive済みを含めて保持する。"""
    from .models import VariationPromptComponentRecord
    from .variation_program_postgres import PostgresPromptProgramStore
    from .variation_starter_library import starter_components

    existing = set((await session.scalars(select(VariationPromptComponentRecord.namespace_path).where(
        VariationPromptComponentRecord.workspace_id == workspace_id,
        VariationPromptComponentRecord.project_id == project_id,
    ))).all())
    store = PostgresPromptProgramStore(None, session=session)
    created = 0
    for source in starter_components():
        if source["namespace_path"] in existing:
            continue
        await store._create_component_in_session(session, (workspace_id, project_id, principal_id, "editor"), source)
        created += 1
    return created


def _missing_relation(exc: BaseException) -> bool:
    text = str(exc).casefold()
    return "no such table" in text or "undefinedtable" in text or "does not exist" in text or "no such column" in text


def _starter_preset_create_payload(item: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize a library preset into a PresetCreate payload, or skip it."""

    builtin_key = str(item.get("builtin_key") or item.get("key") or "").strip()
    if not builtin_key:
        return None
    name = str(item.get("name") or item.get("label") or "").strip()
    if not name:
        return None
    prompt = item.get("prompt")
    negative = str(item.get("negative") or item.get("negative_prompt") or "").strip()
    if isinstance(prompt, Mapping):
        prompt_payload: Any = dict(prompt)
        if negative and "negative" not in prompt_payload:
            prompt_payload["negative"] = negative
    elif negative:
        prompt_payload = {"positive": str(prompt or "").strip(), "negative": negative}
    else:
        prompt_payload = str(prompt or "").strip()
    if prompt_payload in ("", {}, None):
        return None
    metadata = dict(item.get("metadata") or {}) if isinstance(item.get("metadata"), Mapping) else {}
    metadata["builtin_key"] = builtin_key
    image_settings = dict(item.get("image_settings") or {}) if isinstance(item.get("image_settings"), Mapping) else {}
    generation_settings = dict(item.get("generation_settings") or {}) if isinstance(item.get("generation_settings"), Mapping) else {}
    return {
        "name": name,
        "description": str(item.get("description") or "").strip(),
        "prompt": prompt_payload,
        "image_settings": image_settings,
        "generation_settings": generation_settings,
        "metadata": metadata,
    }


async def _provision_starter_presets(session: Any, workspace_id: str, project_id: str, principal_id: str) -> int:
    """Install additive JSON presets once. Deleted/archived builtins stay gone."""

    try:
        from .models import PresetRecord, PresetRevisionRecord
        from .preset import PresetCreate, PresetValidationError, _canonical_checksum, _revision_payload
        from .variation_starter_library import starter_presets
    except Exception:
        return 0

    sources = starter_presets()
    if not sources:
        return 0
    try:
        revisions = list(
            (
                await session.scalars(
                    select(PresetRevisionRecord).where(
                        PresetRevisionRecord.workspace_id == workspace_id,
                        PresetRevisionRecord.project_id == project_id,
                    )
                )
            ).all()
        )
    except Exception as exc:
        if _missing_relation(exc):
            return 0
        raise

    claimed: set[str] = set()
    for revision in revisions:
        metadata = _field(revision, "metadata_json") or {}
        if isinstance(metadata, Mapping):
            key = str(metadata.get("builtin_key") or "").strip().casefold()
            if key:
                claimed.add(key)

    from .domain import opaque_id, utc_now

    created = 0
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        payload = _starter_preset_create_payload(source)
        if payload is None:
            continue
        builtin_key = str(payload["metadata"]["builtin_key"]).strip()
        identity = builtin_key.casefold()
        if identity in claimed:
            continue
        try:
            typed = PresetCreate.model_validate(payload)
        except (PresetValidationError, ValueError):
            continue
        now = utc_now()
        values = typed.model_dump(mode="python")
        preset_id = opaque_id("pst")
        revision_id = opaque_id("psr")
        values.update(
            {
                "preset_id": preset_id,
                "revision": 1,
                "workspace_id": workspace_id,
                "project_id": project_id,
                "owner_principal_id": principal_id,
                "revision_id": revision_id,
                "created_at": now,
            }
        )
        values["checksum"] = _canonical_checksum(_revision_payload(values))
        session.add(
            PresetRecord(
                id=preset_id,
                workspace_id=workspace_id,
                project_id=project_id,
                owner_principal_id=principal_id,
                latest_revision_id=revision_id,
                status="active",
                deleted_at=None,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            PresetRevisionRecord(
                id=revision_id,
                preset_id=preset_id,
                workspace_id=workspace_id,
                project_id=project_id,
                owner_principal_id=principal_id,
                revision=1,
                name=values["name"],
                description=values.get("description", ""),
                prompt_json=values.get("prompt", ""),
                image_settings_json=values.get("image_settings", {}),
                generation_settings_json=values.get("generation_settings", {}),
                attachments_json=[],
                model_id=values.get("model_id"),
                model_family=values.get("model_family"),
                metadata_json=values.get("metadata", {}),
                checksum=values["checksum"],
                immutable=True,
                created_by_principal_id=principal_id,
                created_at=now,
            )
        )
        claimed.add(identity)
        created += 1
    if created:
        await session.flush()
    return created


async def provision_builtin_prompt_programs(
    session_factory: Any,
    *,
    scope: ScopeContext | Mapping[str, Any] | None = None,
    workspace_id: str | None = None,
    project_id: str | None = None,
    principal_id: str | None = None,
    program_id: str | None = None,
    program_revision_id: str | None = None,
    schema_id: str | None = None,
    schema_revision_id: str | None = None,
    initialize_empty_project: bool = False,
) -> dict[str, Any]:
    """Provision Direct Compose + default Prompt Schema for one tenant.

    The function is intentionally explicit about scope and principal.  It
    does not inspect browser payloads or mutate any row
    whose canonical identity/checksum is not exactly the server blueprint.
    """

    if session_factory is None:
        raise BuiltinProvisioningError("PostgreSQL session factory is not configured")
    workspace_id, project_id, principal_id = _scope_values(
        scope,
        workspace_id=workspace_id,
        project_id=project_id,
        principal_id=principal_id,
    )
    try:
        session_context = session_factory() if callable(session_factory) else session_factory
        async with session_context as session:
            async with session.begin():
                await _advisory_lock(session, workspace_id, project_id)
                if initialize_empty_project:
                    from .models import (
                        Project,
                        ProjectMembership,
                        VariationPromptProgramRecord,
                        VariationPromptSchemaRecord,
                    )

                    # Project作成の再送では、作成後の権限変更とユーザー編集を尊重する。
                    # 起動時の厳格なcanonical検査は従来どおり別経路で維持する。
                    membership = await session.scalar(
                        select(ProjectMembership).where(
                            ProjectMembership.workspace_id == workspace_id,
                            ProjectMembership.project_id == project_id,
                            ProjectMembership.principal_id == principal_id,
                        ).with_for_update(read=True)
                    )
                    project = await session.scalar(
                        select(Project).where(
                            Project.workspace_id == workspace_id,
                            Project.id == project_id,
                            Project.archived.is_(False),
                        ).with_for_update(read=True)
                    )
                    if project is None or membership is None or membership.role not in {
                        MembershipRole.OWNER.value,
                        MembershipRole.ADMIN.value,
                        MembershipRole.EDITOR.value,
                    }:
                        return {"noop": True, "skipped": "project_not_writable"}
                    for record in (VariationPromptProgramRecord, VariationPromptSchemaRecord):
                        existing = await session.scalar(
                            select(record.id).where(
                                record.workspace_id == workspace_id,
                                record.project_id == project_id,
                            ).limit(1)
                        )
                        # archivedも含め、定義があれば初期化済みの利用者catalogとして扱う。
                        if existing is not None:
                            return {"noop": True, "skipped": "existing_catalog"}
                identities = await _resolve_builtin_ids(
                    session,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    program_id=program_id,
                    program_revision_id=program_revision_id,
                    schema_id=schema_id,
                    schema_revision_id=schema_revision_id,
                )

                program_revision = builtin_direct_compose_program_revision(
                    program_id=identities["program_id"],
                    revision_id=identities["program_revision_id"],
                )
                schema_revision = builtin_prompt_schema_revision(
                    schema_id=identities["schema_id"],
                    revision_id=identities["schema_revision_id"],
                )
                program_definition = _definition_for_program(program_revision)
                schema_definition = _definition_for_schema(schema_revision)

                program_result = await _provision_one(
                    session,
                    kind="program",
                    workspace_id=workspace_id,
                    project_id=project_id,
                    principal_id=principal_id,
                    stable_id=identities["program_id"],
                    revision_id=identities["program_revision_id"],
                    label=program_revision.label,
                    definition=program_definition,
                    checksum=program_revision.checksum,
                )
                schema_result = await _provision_one(
                    session,
                    kind="schema",
                    workspace_id=workspace_id,
                    project_id=project_id,
                    principal_id=principal_id,
                    stable_id=identities["schema_id"],
                    revision_id=identities["schema_revision_id"],
                    label=schema_revision.label,
                    definition=schema_definition,
                    checksum=schema_revision.checksum,
                )
                # Direct Compose is intentionally fixed/off-only; continuous generation
                # needs its own immutable Pose-first program, not random overrides on it.
                from hashlib import sha256

                from .variation_program import (
                    builtin_character_scene_collection_program_revision,
                    builtin_character_scene_program_revision,
                )

                scope_suffix = sha256(f"{workspace_id}\0{project_id}".encode()).hexdigest()[:20]
                scene_revision = builtin_character_scene_program_revision(
                    program_id=f"vpg_character_scene_{scope_suffix}",
                    revision_id=f"vpgr_character_scene_v1_{scope_suffix}",
                )
                scene_result = await _provision_one(
                    session, kind="program", workspace_id=workspace_id, project_id=project_id,
                    principal_id=principal_id, stable_id=scene_revision.prompt_program_id,
                    revision_id=scene_revision.prompt_program_revision_id, label=scene_revision.label,
                    definition=_definition_for_program(scene_revision), checksum=scene_revision.checksum,
                )
                scene_set_revision = builtin_character_scene_collection_program_revision(
                    program_id=f"vpg_character_scene_set_{scope_suffix}",
                    revision_id=f"vpgr_character_scene_set_v1_{scope_suffix}",
                )
                scene_set_result = await _provision_one(
                    session, kind="program", workspace_id=workspace_id, project_id=project_id,
                    principal_id=principal_id, stable_id=scene_set_revision.prompt_program_id,
                    revision_id=scene_set_revision.prompt_program_revision_id, label=scene_set_revision.label,
                    definition=_definition_for_program(scene_set_revision), checksum=scene_set_revision.checksum,
                )
                components_created = await _provision_starter_components(session, workspace_id, project_id, principal_id)
                try:
                    presets_created = await _provision_starter_presets(session, workspace_id, project_id, principal_id)
                except Exception as exc:
                    if _missing_relation(exc):
                        presets_created = 0
                    else:
                        raise
    except BuiltinProvisioningError:
        raise
    except Exception as exc:
        # Keep direct callers on the same sanitized error contract used by the
        # API startup hook; SQL/DSN/principal details stay in the exception
        # cause for operator diagnostics but never cross the API boundary.
        raise BuiltinProvisioningError("server-owned Prompt Program provisioning failed") from exc
    return {
        "program": program_result,
        "schema": schema_result,
        "scope": {
            "workspace_id": workspace_id,
            "project_id": project_id,
        },
        "created": int(bool(program_result["created"])) + int(bool(schema_result["created"])),
        "scene_program": scene_result,
        "scene_set_program": scene_set_result,
        "components_created": components_created,
        "presets_created": presets_created,
        "noop": (
            not program_result["created"]
            and not schema_result["created"]
            and not scene_result["created"]
            and not scene_set_result["created"]
            and components_created == 0
            and presets_created == 0
        ),
    }


# Public aliases used by startup hooks and migration tooling.
provision_builtin_prompt_program_and_schema = provision_builtin_prompt_programs
provision_builtin_programs = provision_builtin_prompt_programs
provision_builtin = provision_builtin_prompt_programs
provision_prompt_program_builtins = provision_builtin_prompt_programs
ensure_builtin_prompt_programs = provision_builtin_prompt_programs
provision_builtin_variation_programs = provision_builtin_prompt_programs
ensure_builtin_programs = provision_builtin_prompt_programs
ensure_server_owned_prompt_programs = provision_builtin_prompt_programs


__all__ = [
    "BUILTIN_DIRECT_COMPOSE_PROGRAM_ID",
    "BUILTIN_DIRECT_COMPOSE_PROGRAM_REVISION_ID",
    "BUILTIN_PROMPT_SCHEMA_ID",
    "BUILTIN_PROMPT_SCHEMA_REVISION_ID",
    "DEFAULT_PROMPT_SCHEMA_BUILTIN_KEY",
    "DEFAULT_PROMPT_SCHEMA_ID",
    "DEFAULT_PROMPT_SCHEMA_REVISION_ID",
    "DIRECT_COMPOSE_PROGRAM_BUILTIN_KEY",
    "DIRECT_COMPOSE_PROGRAM_ID",
    "DIRECT_COMPOSE_PROGRAM_REVISION_ID",
    "BuiltinProvisioningError",
    "ensure_builtin_programs",
    "ensure_builtin_prompt_programs",
    "ensure_server_owned_prompt_programs",
    "provision_builtin",
    "provision_builtin_programs",
    "provision_builtin_prompt_program_and_schema",
    "provision_builtin_prompt_programs",
    "provision_builtin_variation_programs",
    "provision_prompt_program_builtins",
    "scoped_builtin_prompt_ids",
]
