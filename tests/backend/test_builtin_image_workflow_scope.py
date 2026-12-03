"""durable builtin image workflow登録がscope間で衝突しない契約。"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib

import pytest
from generation_studio.domain import (
    DomainError,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    body_digest,
    opaque_id,
)
from generation_studio.image_profile_rules import ANIMA_LAVENDER_WORKFLOW
from generation_studio.image_workflows import (
    BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID,
    BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID,
    builtin_anima_workflow_definition,
    ensure_builtin_image_workflows,
    provision_builtin_moss_image_workflow,
)
from generation_studio.moss_image_workflows import BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
from generation_studio.workflow import (
    WorkflowDefinitionInput,
    WorkflowRegistry,
    canonical_json,
    definition_semantic_payload,
)


def _scope(suffix: str) -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_owner_{suffix}12345678",
        session_id=f"ses_session_{suffix}12345678",
        workspace_id=f"wsp_workspace_{suffix}12345678",
        project_id=f"prj_project_{suffix}12345678",
        role=MembershipRole.OWNER,
    )


class _GlobalDefinitionIdRegistry:
    """DB全体のdefinition PKを再現する小さなdurable registry double。"""

    is_fake = False

    def __init__(self) -> None:
        self.definitions: dict[str, tuple[ScopeContext, dict[str, object]]] = {}
        self.receipts: dict[tuple[str, str, str, str], dict[str, object]] = {}
        self.receipt_digests: dict[tuple[str, str, str, str], str] = {}
        self.calls: list[dict[str, object]] = []
        self.version_calls: list[str] = []

    async def create_definition(
        self,
        scope: ScopeContext,
        payload: Mapping[str, object],
        *,
        idempotency_key: str | None = None,
        adapter: object | None = None,
    ) -> dict[str, object]:
        del adapter
        assert idempotency_key is not None
        self.calls.append(dict(payload))
        receipt_key = (
            scope.principal_id,
            scope.workspace_id,
            scope.project_id or "",
            idempotency_key,
        )
        previous = self.receipts.get(receipt_key)
        if previous is not None:
            if self.receipt_digests[receipt_key] != body_digest(dict(payload)):
                raise IdempotencyConflict("workflow idempotency key was reused with a different request")
            return previous

        definition_id = str(payload.get("definition_id") or opaque_id("wfd"))
        if definition_id in self.definitions:
            raise DomainError("workflow definition registration conflict")
        version_id = opaque_id("wfv")
        result: dict[str, object] = {
            "workflow_definition_id": definition_id,
            "workflow_version_id": version_id,
            "definition_hash": "a" * 64,
            "compiled_graph_hash": "b" * 64,
            "compiler_version": "test",
            "verification": "unverified",
            "active": False,
            "immutable": True,
        }
        self.definitions[definition_id] = (scope, result)
        self.receipts[receipt_key] = result
        self.receipt_digests[receipt_key] = body_digest(dict(payload))
        return result

    async def create_version(
        self,
        scope: ScopeContext,
        definition_id: str,
        payload: Mapping[str, object],
        *,
        idempotency_key: str | None = None,
        adapter: object | None = None,
    ) -> dict[str, object]:
        del scope, payload, idempotency_key, adapter
        self.version_calls.append(definition_id)
        return {
            "workflow_definition_id": definition_id,
            "workflow_version_id": opaque_id("wfv"),
            "definition_hash": "c" * 64,
            "compiled_graph_hash": "d" * 64,
            "compiler_version": "test",
        }


class _CrossPrincipalMossRegistry:
    """principal別receiptでも同一projectの既存MOSSを読めるdouble。"""

    is_fake = False
    compiler_version = "test"

    def __init__(self) -> None:
        # SFTとDMDの2定義をname単位で保持する。
        self.created: dict[str, dict[str, object]] = {}
        self.create_calls = 0

    async def list_definitions(self, scope: ScopeContext) -> list[dict[str, object]]:
        return [
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "name": created["name"],
                "versions": [
                    {
                        "workflow_version_id": created["workflow_version_id"],
                        "definition_hash": created["definition_hash"],
                        "immutable": True,
                    }
                ],
            }
            for created in self.created.values()
        ]

    async def get_version(self, scope: ScopeContext, version_id: str) -> dict[str, object]:
        created = next(item for item in self.created.values() if item["workflow_version_id"] == version_id)
        assert scope.project_id == created["project_id"]
        return dict(created)

    async def create_definition(
        self,
        scope: ScopeContext,
        payload: Mapping[str, object],
        *,
        idempotency_key: str | None = None,
        adapter: object | None = None,
    ) -> dict[str, object]:
        del idempotency_key, adapter
        self.create_calls += 1
        definition = WorkflowDefinitionInput.model_validate(payload)
        assert definition.name not in self.created
        compiled = WorkflowRegistry._compile(definition, server_values={})
        semantic_hash = hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest()
        graph_hash = hashlib.sha256(canonical_json(compiled).encode()).hexdigest()
        index = len(self.created) + 1
        self.created[definition.name] = created = {
            "workflow_definition_id": f"wfd_cross_principal_moss_{index}",
            "workflow_version_id": f"wfv_cross_principal_moss_{index}",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "name": definition.name,
            "definition_hash": semantic_hash,
            "compiled_graph_hash": graph_hash,
            "compiler_version": self.compiler_version,
            "studio_definition": definition.model_dump(mode="json"),
            "compiled_graph": compiled,
            "verification": "unverified",
            "active": False,
            "immutable": True,
        }
        return dict(created)


@pytest.mark.asyncio
async def test_durable_anima_registration_delegates_definition_id_to_server_per_scope():
    registry = _GlobalDefinitionIdRegistry()
    first_scope = _scope("first_")
    second_scope = _scope("second_")

    # 本番PostgreSQLのglobal PK衝突を再現する旧行。別scopeの行は変更しない。
    registry.definitions[BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID] = (
        first_scope,
        {"workflow_definition_id": BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID},
    )

    first = await ensure_builtin_image_workflows(
        registry,
        family_id="builtin_anima",
        scope=second_scope,
    )
    second = await ensure_builtin_image_workflows(
        registry,
        family_id="builtin_anima",
        scope=second_scope,
    )

    assert first == second
    assert first["workflow_definition_id"] != BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID
    assert str(first["workflow_definition_id"]).startswith("wfd_")
    assert "definition_id" not in registry.calls[0]
    assert registry.definitions[BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID][0] == first_scope
    assert len(registry.definitions) == 2

    sdxl = await ensure_builtin_image_workflows(
        registry,
        family_id="builtin_sdxl",
        scope=second_scope,
    )
    assert str(sdxl["workflow_definition_id"]).startswith("wfd_")
    assert "definition_id" not in registry.calls[-1]
    assert len(registry.definitions) == 3


@pytest.mark.asyncio
async def test_legacy_anima_receipt_replays_with_the_historical_fixed_id():
    registry = _GlobalDefinitionIdRegistry()
    current_scope = _scope("legacy_")
    legacy_payload = builtin_anima_workflow_definition().model_dump(mode="json")
    legacy_payload["definition_id"] = BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID
    receipt_key = (
        current_scope.principal_id,
        current_scope.workspace_id,
        current_scope.project_id or "",
        "builtin-image-anima-v1",
    )
    legacy_result = {
        "workflow_definition_id": BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID,
        "workflow_version_id": opaque_id("wfv"),
        "definition_hash": "a" * 64,
        "compiled_graph_hash": "b" * 64,
        "compiler_version": "legacy",
    }
    registry.definitions[BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID] = (current_scope, legacy_result)
    registry.receipts[receipt_key] = legacy_result
    registry.receipt_digests[receipt_key] = body_digest(legacy_payload)

    replay = await ensure_builtin_image_workflows(
        registry,
        family_id="builtin_anima",
        scope=current_scope,
    )

    assert replay == legacy_result
    assert replay["workflow_definition_id"] == BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID
    assert registry.calls[-1].get("definition_id") == BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID


@pytest.mark.asyncio
async def test_lavender_v2_uses_the_server_issued_v1_definition_id():
    registry = _GlobalDefinitionIdRegistry()
    current_scope = _scope("lavender_")

    result = await ensure_builtin_image_workflows(
        registry,
        family_id=ANIMA_LAVENDER_WORKFLOW,
        scope=current_scope,
    )

    assert result["workflow_definition_id"] != BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID
    assert "definition_id" not in registry.calls[0]
    assert registry.version_calls == [result["workflow_definition_id"]]


@pytest.mark.asyncio
async def test_moss_seed_is_idempotent_scoped_and_stays_unverified():
    registry = _GlobalDefinitionIdRegistry()
    first_scope = _scope("moss_first_")
    second_scope = _scope("moss_second_")

    first = await provision_builtin_moss_image_workflow(
        registry,
        scope=first_scope,
    )
    replay = await provision_builtin_moss_image_workflow(
        registry,
        scope=first_scope,
    )
    second = await provision_builtin_moss_image_workflow(
        registry,
        scope=second_scope,
    )

    assert first == replay
    assert first["workflow_definition_id"] != second["workflow_definition_id"]
    assert first["workflow_definition_id"] != BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID
    # SFTと同じ基底重みのDMD 8-stepも一緒にseedされる（provisionごとに2定義）。
    assert registry.calls[0]["name"] == "Generation Studio MOSS-Image SFT BF16"
    assert registry.calls[1]["name"] == "Generation Studio MOSS-Image SFT BF16 DMD 8-step"
    assert first["verification"] == "unverified"
    assert first["active"] is False
    assert first["immutable"] is True
    assert len(registry.calls) == 6
    assert len(registry.definitions) == 4


@pytest.mark.asyncio
async def test_moss_seed_reuses_exact_project_definition_across_principals():
    registry = _CrossPrincipalMossRegistry()
    launcher_scope = _scope("moss_launcher_")
    project_owner_scope = launcher_scope.model_copy(
        update={"principal_id": "prn_project_owner_12345678"}
    )

    first = await provision_builtin_moss_image_workflow(
        registry,
        scope=launcher_scope,
    )
    assert len(registry.created) == 2
    for created in registry.created.values():
        created["verification"] = "verified"
        created["active"] = True
    replay = await provision_builtin_moss_image_workflow(
        registry,
        scope=project_owner_scope,
    )

    assert replay["workflow_definition_id"] == first["workflow_definition_id"]
    assert replay["workflow_version_id"] == first["workflow_version_id"]
    assert registry.create_calls == 2
    assert replay["verification"] == "verified"
    assert replay["active"] is True
    assert replay["immutable"] is True


@pytest.mark.asyncio
async def test_in_process_builtin_anima_id_remains_stable_for_fixture_contract():
    record = await ensure_builtin_image_workflows(
        WorkflowRegistry(),
        family_id="builtin_anima",
    )

    assert record.definition_id == BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID
