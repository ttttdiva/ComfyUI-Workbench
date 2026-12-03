"""公式Klein固定命令だけの登録例外と拒否境界を確認する。"""

from __future__ import annotations

import hashlib
import os
from copy import deepcopy

import pytest
from generation_studio.domain import DomainError, MembershipRole, ScopeContext
from generation_studio.flux3_klein_workflows import builtin_flux3_klein_workflow_definition
from generation_studio.workflow import (
    InMemoryWorkflowRegistry,
    PostgresWorkflowRegistry,
    _assert_persisted_version_safe,
    canonical_json,
    definition_semantic_payload,
    normalize_definition_payload,
    validate_api_graph,
)
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


def _scope():
    return ScopeContext(
        principal_id="prn_core_contract_editor",
        session_id="ses_flux3_registration",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role=MembershipRole.OWNER,
    )


@pytest.mark.parametrize("variant", ["base", "distilled"])
@pytest.mark.parametrize("mode", ["t2i", "image_edit"])
async def test_builtin_registration_preserves_immutable_unverified_graph(variant, mode):
    definition = builtin_flux3_klein_workflow_definition(variant=variant, mode=mode)
    normalized, graph, _, _ = normalize_definition_payload(definition.model_dump(mode="json"))
    assert normalized == definition
    assert graph == definition.graph_template
    registry = InMemoryWorkflowRegistry()
    row = await registry.create_definition(
        _scope(), definition.model_dump(mode="json"), idempotency_key=f"{variant}-{mode}"
    )
    _assert_registered(row, definition)
    with pytest.raises(DomainError, match="active, verified"):
        await registry.assert_render_profile_allowed(_scope(), row["workflow_version_id"], {})


def _assert_registered(row, definition):
    assert row["immutable"] is True
    assert row["active"] is False
    assert row["verification"] == "unverified"
    assert row["compiled_graph"] == definition.graph_template
    assert row["definition_hash"] == hashlib.sha256(
        canonical_json(definition_semantic_payload(definition)).encode()
    ).hexdigest()
    assert row["compiled_graph_hash"] == hashlib.sha256(
        canonical_json(definition.graph_template).encode()
    ).hexdigest()
    _assert_persisted_version_safe(row)


@pytest.mark.parametrize("mode", ["t2i", "image_edit"])
@pytest.mark.parametrize("mutation", [
    "append_character", "relative_path", "absolute_path", "traversal",
    "credential", "other_class", "other_input", "case_input", "nested", "other_node",
])
def test_builtin_text_exception_is_exact_and_does_not_hide_unsafe_inputs(mode, mutation):
    graph = deepcopy(builtin_flux3_klein_workflow_definition(mode=mode).graph_template)
    node = graph["11"]
    original = node["inputs"]["value"]
    if mutation == "append_character":
        node["inputs"]["value"] += "x"
    elif mutation == "relative_path":
        node["inputs"]["value"] = "private/data.json"
    elif mutation == "absolute_path":
        node["inputs"]["value"] = "C:\\private\\data.json"
    elif mutation == "traversal":
        node["inputs"]["value"] = "../data.json"
    elif mutation == "credential":
        node["inputs"]["api_key"] = "synthetic-credential"
    elif mutation == "other_class":
        node["class_type"] = "ArbitraryLoader"
    elif mutation == "other_input":
        node["inputs"] = {"text": original}
    elif mutation == "case_input":
        node["inputs"] = {"Value": original}
    elif mutation == "nested":
        node["inputs"]["value"] = {"value": original}
    elif mutation == "other_node":
        graph["99"] = {"class_type": "ArbitraryLoader", "inputs": {"value": "private/data.json"}}
    with pytest.raises(ValueError):
        validate_api_graph(graph, allow_empty=False)


@pytest.mark.skipif(
    not os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL"),
    reason="専用PostgreSQL runnerから実行する受入試験",
)
@pytest.mark.parametrize("variant", ["base", "distilled"])
@pytest.mark.parametrize("mode", ["t2i", "image_edit"])
async def test_builtin_official_postgres_registration(variant, mode):
    database_url = os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    url = make_url(database_url)
    assert url.host == "127.0.0.1" and url.database == "core_contract_fixture"
    engine = create_async_engine(database_url)
    try:
        async with engine.connect() as connection:
            assert await connection.scalar(text("select current_database()")) == "core_contract_fixture"
        registry = PostgresWorkflowRegistry(async_sessionmaker(engine, expire_on_commit=False))
        definition = builtin_flux3_klein_workflow_definition(variant=variant, mode=mode)
        payload = definition.model_dump(mode="json")
        key = f"flux3-registration-{variant}-{mode}"
        row = await registry.create_definition(_scope(), payload, idempotency_key=key)
        _assert_registered(row, definition)
        replay = await registry.create_definition(_scope(), payload, idempotency_key=key)
        assert replay["workflow_version_id"] == row["workflow_version_id"]
        reloaded = await registry.get_version(_scope(), row["workflow_version_id"])
        _assert_registered(reloaded, definition)
        with pytest.raises(DomainError):
            await registry.assert_render_profile_allowed(_scope(), row["workflow_version_id"], {})
        from tests.backend.test_flux3_klein_verification import make_case

        _, evidence, _, _, _, adapter = make_case(variant, mode, 2 if mode == "image_edit" else 0)
        verified = await registry.verify(
            _scope(), row["workflow_version_id"], evidence,
            adapter=adapter, idempotency_key=key + "-verify",
        )
        assert verified["verification"] == "verified"
        assert verified["active"] is True
        payload["graph_template"]["11"]["inputs"]["value"] += "x"
        with pytest.raises(ValueError):
            await registry.create_definition(_scope(), payload, idempotency_key=key + "-modified")
    finally:
        await engine.dispose()
