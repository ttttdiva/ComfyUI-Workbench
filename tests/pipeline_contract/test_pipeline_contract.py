from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from referencing import Registry, Resource

from packages.contracts.validate import (
    validate_pipeline_invalidation_semantics,
    validate_pipeline_plan_semantics,
    validate_pipeline_rerun_semantics,
)
from generation_studio.domain import (
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
)
from generation_studio.pipeline import (
    FencingError,
    InMemoryPipelineStore,
    InvalidPipelineInput,
    PipelineIdentityAssetBinding,
    PipelineIdentityBinding,
    PipelineNotFound,
    StaleInputError,
    default_stage_contracts,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = ROOT / "packages/contracts/json-schema"


def _scope(suffix: str = "a") -> ScopeContext:
    token = suffix * 12
    return ScopeContext(
        principal_id=f"prn_{token}", session_id=f"ses_{token}", workspace_id=f"wsp_{token}",
        project_id=f"prj_{token}", role=MembershipRole.OWNER,
    )


def _schema_errors(name: str, value: Any) -> list[str]:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in SCHEMA_ROOT.glob("*.schema.json")]
    registry = Registry().with_resources(
        (document["$id"], Resource.from_contents(document)) for document in documents if isinstance(document.get("$id"), str)
    )
    schema = json.loads((SCHEMA_ROOT / name).read_text(encoding="utf-8"))
    return [error.message for error in Draft202012Validator(schema, registry=registry).iter_errors(value)]


def _stage_projection(value: Any) -> dict[str, Any]:
    result = value.model_dump(mode="json") if hasattr(value, "model_dump") else copy.deepcopy(value)
    result.pop("manifest", None)
    return result


def _run_projection(value: Any) -> dict[str, Any]:
    result = value.model_dump(mode="json") if hasattr(value, "model_dump") else copy.deepcopy(value)
    result.pop("identity_ref", None)
    result["stage_runs"] = [_stage_projection(item) for item in value.stage_runs]
    return result


def _invalidation_receipt(run: Any, raw: dict[str, Any]) -> dict[str, Any]:
    retained = []
    for stage in run.stage_runs:
        if stage.stage_index < raw["from_stage"]:
            retained.extend(item.model_dump(mode="json") for item in stage.output_refs)
    body = {
        "pipeline_run_id": run.pipeline_run_id,
        "from_stage": raw["from_stage"],
        "affected_stage_run_ids": list(raw["affected_stage_run_ids"]),
        "invalidated_stage_indices": list(range(raw["from_stage"], 4)),
        "retained_intermediates": retained,
        "reason": raw["reason"],
        "invalidation_checksum": "0" * 64,
        "created_at": "2026-08-08T00:00:00Z",
    }
    return body


def test_pipeline_stage_type_vocabulary_and_transport_security() -> None:
    schema = json.loads((SCHEMA_ROOT / "pipeline-stage-contract.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["stage_type"]["enum"] == [
        "composition", "identity_replace", "img2img", "inpaint", "repair", "upscale", "external_handoff", "custom",
    ]
    binding = {"ref_type": "asset", "ref_id": "ast_aaaaaaaaaaaa", "checksum": "0" * 64, "role": "source"}
    assert _schema_errors("pipeline-binding.schema.json", binding) == []
    assert _schema_errors("pipeline-binding.schema.json", {**binding, "ref_id": "idv_aaaaaaaaaaaa"})
    assert _schema_errors("pipeline-binding.schema.json", {**binding, "ref_id": "C:\\private\\source.png"})
    unsafe_stage = default_stage_contracts()[0].model_dump(mode="json")
    unsafe_stage["bindings"] = {"raw_graph": "not-allowed"}
    assert _schema_errors("pipeline-stage-contract.schema.json", unsafe_stage)


def test_pipeline_e2e_pipe_01_through_12_contract_and_partial_rerun() -> None:
    async def scenario() -> None:
        scope = _scope()
        identity_resolver = _ScopedIdentityResolver()
        store = _identity_store(identity_resolver)
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity_a = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        identity_b = await store.register_source(scope, "identity", "idv_bbbbbbbbbbbb")
        identity_resolver.set(
            scope,
            identity_a.ref_id,
            identity_a.checksum,
            backing_assets=(("ast_identity_e2e_a", "1" * 64),),
        )
        identity_resolver.set(
            scope,
            identity_b.ref_id,
            identity_b.checksum,
            backing_assets=(("ast_identity_e2e_b", "2" * 64),),
        )
        await store.register_source(scope, "asset", "ast_identity_e2e_a", "1" * 64)
        await store.register_source(scope, "asset", "ast_identity_e2e_b", "2" * 64)

        # E2E-PIPE-01: immutable Pattern Version selector.
        plan = await store.create_pipeline(
            scope, {"pattern_ref": pattern.model_dump(mode="json")}, idempotency_key="pipeline-plan-001",
        )
        plan_document = plan.model_dump(mode="json")
        assert _schema_errors("pipeline-plan.schema.json", plan_document) == []
        assert validate_pipeline_plan_semantics(plan_document) == []

        # E2E-PIPE-02..09: identity-neutral composition, replacement, polish,
        # final output and complete three-stage lineage.
        first = await store.create_run(
            scope, plan.pipeline_id, identity_source=_identity_source_payload(identity_a.ref_id), idempotency_key="pipeline-run-identity-a-001",
            pin_intermediate=(1,), seed=101,
        )
        first_document = _run_projection(first)
        assert _schema_errors("pipeline-run.schema.json", first_document) == []
        assert [stage["stage_type"] for stage in first_document["stage_runs"]] == ["composition", "identity_replace", "repair"]
        composition = first.stage_runs[0]
        assert composition.output_refs[0].kind == "intermediate"
        assert composition.output_refs[0].pinned is True
        assert composition.output_refs[0].cas_ref.metadata["identity_neutral"] is True
        assert composition.output_refs[0].cas_ref.metadata["crop"] is None
        assert first.stage_runs[1].output_refs[0].cas_ref.metadata["composition_preserved"] is True
        assert first.final_output_ref is not None and first.final_output_ref.kind == "final"
        for stage in first.stage_runs:
            assert _schema_errors("pipeline-stage-run.schema.json", _stage_projection(stage)) == []
            for output in stage.output_refs:
                assert _schema_errors("pipeline-intermediate.schema.json", output.model_dump(mode="json")) == []
                assert output.checksum == output.cas_ref.checksum
        lineage = await store.get_lineage(scope, first.pipeline_run_id)
        assert [item["stage_index"] for item in lineage["stages"]] == [3, 2, 1]

        # E2E-PIPE-10..12: rerun Stage 2 only and apply another identity while
        # retaining the exact Stage 1 Run/output/checksum.
        second = await store.rerun_from_stage(
            scope, first.pipeline_run_id, stage_index=2, identity_source=_identity_source_payload(identity_b.ref_id),
            idempotency_key="pipeline-rerun-identity-b-001",
        )
        second_document = _run_projection(second)
        assert _schema_errors("pipeline-run.schema.json", second_document) == []
        assert validate_pipeline_rerun_semantics(first_document, second_document, 2) == []
        assert second.stage_runs[0].stage_run_id == first.stage_runs[0].stage_run_id
        assert second.stage_runs[0].output_refs[0].checksum == composition.output_refs[0].checksum
        assert second.identity_ref.ref_id == identity_b.ref_id
        assert second.stage_runs[1].output_refs[0].checksum != first.stage_runs[1].output_refs[0].checksum

        invalidated = await store.invalidate_for_change(scope, second.pipeline_run_id, change_type="identity")
        receipt = _invalidation_receipt(second, invalidated)
        assert _schema_errors("pipeline-invalidation.schema.json", receipt) == []
        assert validate_pipeline_invalidation_semantics(receipt) == []
        assert receipt["invalidated_stage_indices"] == [2, 3]
        assert [item["checksum"] for item in receipt["retained_intermediates"]] == [composition.output_refs[0].checksum]

    asyncio.run(scenario())


def test_pipeline_rerun_request_shape_and_negative_semantics() -> None:
    request = {
        "from_stage": 2,
        "mode": "from_stage",
        "identity_source": {"source_type": "identity_version", "source_id": "idv_bbbbbbbbbbbb", "mode": "change"},
        "seed": None,
        "settings": {"denoise": 0.25},
        "skip_optional_stages": [],
        "pin_intermediate": [1],
        "expected_stage_checksums": {"1": "0" * 64},
        "idempotency_key": "pipeline-rerun-002",
    }
    assert _schema_errors("pipeline-rerun.schema.json", request) == []
    assert _schema_errors("pipeline-rerun.schema.json", {**request, "mode": "seed_only", "seed": None})
    assert _schema_errors("pipeline-rerun.schema.json", {**request, "raw_graph": {"1": {}}})

    parent = {"run_id": "run_aaaaaaaaaaaa", "stage_runs": [{"stage_index": 1, "stage_run_id": "sgr_aaaaaaaaaaaa", "output_refs": [{"checksum": "0" * 64}], "input_refs": []}]}
    child = {"parent_run_id": parent["run_id"], "invalidation_from_stage": 2, "invalidated_stage_indices": [2, 3], "stage_runs": [{"stage_index": 1, "stage_run_id": "sgr_bbbbbbbbbbbb", "output_refs": [{"checksum": "1" * 64}], "input_refs": []}]}
    assert any("Stage 1" in error for error in validate_pipeline_rerun_semantics(parent, child, 2))


def test_pipeline_rejects_stale_scope_secret_path_and_idempotency_conflicts() -> None:
    async def scenario() -> None:
        scope = _scope()
        foreign = _scope("b")
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(scope, {"pattern_ref": pattern.model_dump(mode="json")}, idempotency_key="pipeline-negative-plan-001")
        with pytest.raises((ScopeViolation, PipelineNotFound)):
            await store.get_pipeline(foreign, plan.pipeline_id)
        with pytest.raises(ValueError):
            await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-secret-001", settings={"api_key": "never-store"})
        with pytest.raises(ValueError):
            await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-path-001", settings={"source": "C:\\private\\input.png"})
        await store.update_source_checksum(scope, "identity", identity.ref_id, "f" * 64)
        with pytest.raises(StaleInputError):
            await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-stale-001")
        fresh = await store.register_source(scope, "identity", identity.ref_id, "f" * 64)
        first = await store.create_run(scope, plan.pipeline_id, identity_ref=fresh, idempotency_key="pipeline-idem-run-001", seed=1)
        replay = await store.create_run(scope, plan.pipeline_id, identity_ref=fresh, idempotency_key="pipeline-idem-run-001", seed=1)
        assert replay.pipeline_run_id == first.pipeline_run_id
        with pytest.raises(IdempotencyConflict):
            await store.create_run(scope, plan.pipeline_id, identity_ref=fresh, idempotency_key="pipeline-idem-run-001", seed=2)

    asyncio.run(scenario())


class _CompositionResolver:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], dict[str, Any]] = {}

    def set_asset(self, source_id: str, checksum: str) -> None:
        self.values[("asset", source_id)] = {
            "source_ref": {"ref_type": "asset", "ref_id": source_id, "checksum": checksum},
            "resolved_asset_ref": {"ref_type": "asset", "ref_id": source_id, "checksum": checksum},
        }

    def set_output(self, source_id: str, asset_id: str, checksum: str) -> None:
        self.values[("output_version", source_id)] = {
            "source_ref": {"ref_type": "output", "ref_id": source_id, "checksum": checksum},
            "resolved_asset_ref": {"ref_type": "asset", "ref_id": asset_id, "checksum": checksum},
        }

    def set_pattern(self, source_id: str, checksum: str, asset_id: str | None = None, asset_checksum: str | None = None) -> None:
        self.values[("pattern_version", source_id)] = {
            "source_ref": {"ref_type": "pattern", "ref_id": source_id, "checksum": checksum},
            "resolved_asset_ref": (
                {"ref_type": "asset", "ref_id": asset_id, "checksum": asset_checksum}
                if asset_id is not None and asset_checksum is not None
                else None
            ),
        }

    async def __call__(self, _scope: ScopeContext, source_type: str, source_id: str) -> dict[str, Any]:
        value = self.values.get((source_type, source_id))
        if value is None:
            raise PipelineNotFound(source_id)
        return copy.deepcopy(value)


def test_reuse_01_browser_source_schema_never_accepts_checksum() -> None:
    schema = json.loads((SCHEMA_ROOT / "pipeline-binding.schema.json").read_text(encoding="utf-8"))
    source_schema = schema["$defs"]["compositionSource"]
    validator = Draft202012Validator(source_schema)
    valid = {
        "source_type": "asset",
        "source_id": "ast_composition01",
        "weight": 0.7,
        "mode": "keep",
    }
    assert list(validator.iter_errors(valid)) == []
    assert list(validator.iter_errors({**valid, "checksum": "0" * 64}))
    assert list(validator.iter_errors({**valid, "source_type": "output_version"}))
    assert list(validator.iter_errors({**valid, "weight": 0}))
    assert list(validator.iter_errors({**valid, "weight": 1.1}))


def test_reuse_01_keep_uses_server_binding_and_never_executes_stage_one() -> None:
    async def scenario() -> None:
        scope = _scope()
        resolver = _CompositionResolver()
        resolver.set_asset("ast_composition01", "a" * 64)
        store = InMemoryPipelineStore(composition_source_resolver=resolver)
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity_a = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        identity_b = await store.register_source(scope, "identity", "idv_bbbbbbbbbbbb")

        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "composition_source": {
                    "source_type": "asset",
                    "source_id": "ast_composition01",
                    "weight": 0.7,
                    "mode": "keep",
                },
            },
            idempotency_key="reuse-01-plan-0001",
        )
        binding = plan.stage_contracts[0].bindings
        assert binding["composition_source_checksum"] == "a" * 64
        assert binding["composition_mode"] == "keep"
        assert plan.stage_contracts[1].bindings == binding

        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity_a,
            idempotency_key="reuse-01-run-0001",
        )
        stage_one, stage_two, stage_three = run.stage_runs
        assert stage_one.status == "skipped"
        assert stage_one.skipped is True
        assert stage_one.attempt == 0
        assert stage_one.output_refs == ()
        assert stage_one.manifest is None
        assert stage_two.status == "succeeded"
        assert stage_three.status == "succeeded"
        assert any(getattr(item, "ref_id", None) == "ast_composition01" for item in stage_two.input_refs)
        assert stage_two.manifest is not None
        assert any(getattr(item, "ref_id", None) == "ast_composition01" for item in stage_two.manifest.input_refs)

        child = await store.rerun_from_stage(
            scope,
            run.pipeline_run_id,
            stage_index=2,
            identity_ref=identity_b,
            idempotency_key="reuse-01-rerun-0001",
        )
        assert child.stage_runs[0].stage_run_id == stage_one.stage_run_id
        assert child.stage_runs[0].attempt == 0
        assert child.stage_runs[0].output_refs == ()
        assert child.stage_runs[1].stage_run_id != stage_two.stage_run_id
        assert child.stage_runs[2].stage_run_id != stage_three.stage_run_id

    asyncio.run(scenario())


def test_reuse_01_output_pattern_and_stale_source_fail_closed() -> None:
    async def scenario() -> None:
        scope = _scope()
        resolver = _CompositionResolver()
        resolver.set_asset("ast_composition01", "a" * 64)
        resolver.set_output("outv_composition01", "ast_composition02", "b" * 64)
        resolver.set_pattern("ptv_composition01", "c" * 64, "ast_composition03", "d" * 64)
        store = InMemoryPipelineStore(composition_source_resolver=resolver)
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")

        output_plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "composition_source": {
                    "source_type": "output_version",
                    "source_id": "outv_composition01",
                    "weight": 0.5,
                    "mode": "change",
                },
            },
            idempotency_key="reuse-output-plan-0001",
        )
        assert output_plan.stage_contracts[0].bindings["composition_source_checksum"] == "b" * 64
        assert output_plan.stage_contracts[0].bindings["composition_asset_id"] == "ast_composition02"

        pattern_plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "composition_source": {
                    "source_type": "pattern_version",
                    "source_id": "ptv_composition01",
                    "weight": 0.5,
                    "mode": "keep",
                },
            },
            idempotency_key="reuse-pattern-plan-0001",
        )
        assert pattern_plan.stage_contracts[0].bindings["composition_source_checksum"] == "c" * 64
        assert pattern_plan.stage_contracts[0].bindings["composition_asset_checksum"] == "d" * 64

        stale_plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "composition_source": {
                    "source_type": "asset",
                    "source_id": "ast_composition01",
                    "weight": 1.0,
                    "mode": "keep",
                },
            },
            idempotency_key="reuse-stale-plan-0001",
        )
        resolver.set_asset("ast_composition01", "f" * 64)
        before = (len(store.runs), len(store.stage_runs), len(store.run_idempotency))
        with pytest.raises(StaleInputError):
            await store.create_run(
                scope,
                stale_plan.pipeline_id,
                identity_ref=identity,
                idempotency_key="reuse-stale-run-0001",
                execute=False,
            )
        assert (len(store.runs), len(store.stage_runs), len(store.run_idempotency)) == before

    asyncio.run(scenario())


def test_reuse_01_no_binding_preserves_existing_pipeline_semantics() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-compat-plan-0001",
        )
        assert plan.stage_contracts == default_stage_contracts()
        assert all(not any(key.startswith("composition_") for key in stage.bindings) for stage in plan.stage_contracts)
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-compat-run-0001",
        )
        assert run.stage_runs[0].status == "succeeded"
        assert run.stage_runs[0].output_refs
        assert run.stage_runs[0].manifest is not None

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# REUSE-02 — selective style reuse
#
# These tests deliberately exercise the public pipeline boundary rather than
# a Comfy graph.  ``style_source`` is browser intent only; the resolver is the
# server-owned source of the immutable checksum/backing Asset binding.


class _ScopedStyleResolver:
    """Small server resolver fake with explicit tenant isolation.

    The resolver records every lookup so stale/missing-source tests can prove
    that validation fails before a stage/executor side effect.  It never
    accepts a checksum from the caller.
    """

    def __init__(self) -> None:
        self.values: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, str, str, str]] = []

    @staticmethod
    def _scope_key(scope: ScopeContext) -> tuple[str, str]:
        return scope.workspace_id, scope.project_id or ""

    def set(
        self,
        scope: ScopeContext,
        source_type: str,
        source_id: str,
        checksum: str,
        *,
        asset_id: str | None = None,
        asset_checksum: str | None = None,
    ) -> None:
        source_ref_type = {
            "asset": "asset",
            "output_version": "output",
            "pattern_version": "pattern",
        }[source_type]
        if asset_id is None:
            asset_id = source_id
        if asset_checksum is None:
            asset_checksum = checksum
        self.values[(scope.workspace_id, scope.project_id or "", source_type, source_id)] = {
            "source_ref": {
                "ref_type": source_ref_type,
                "ref_id": source_id,
                "checksum": checksum,
            },
            "resolved_asset_ref": {
                "ref_type": "asset",
                "ref_id": asset_id,
                "checksum": asset_checksum,
            },
        }

    def remove(self, scope: ScopeContext, source_type: str, source_id: str) -> None:
        self.values.pop((scope.workspace_id, scope.project_id or "", source_type, source_id), None)

    async def __call__(self, scope: ScopeContext, source_type: str, source_id: str) -> dict[str, Any]:
        key = (scope.workspace_id, scope.project_id or "", source_type, source_id)
        self.calls.append(key)
        value = self.values.get(key)
        if value is None:
            raise PipelineNotFound(source_id)
        return copy.deepcopy(value)


def _style_binding_document(value: Any) -> dict[str, Any]:
    """Read a canonical style binding from a plan/run/manifest or stage."""

    candidate = getattr(value, "style_binding", None)
    if candidate is None and hasattr(value, "contract"):
        candidate = getattr(value.contract, "style_binding", None)
        if candidate is None:
            raw = getattr(value.contract, "bindings", {})
            candidate = {key: item for key, item in raw.items() if str(key).startswith("style_")}
    if candidate is None:
        raise AssertionError("style binding is missing from the public projection")
    if hasattr(candidate, "model_dump"):
        candidate = candidate.model_dump(mode="json")
    assert isinstance(candidate, dict) and candidate
    return dict(candidate)


def _style_source_payload(
    source_type: str,
    source_id: str,
    *,
    weight: float = 0.65,
    mode: str = "change",
) -> dict[str, Any]:
    return {"source_type": source_type, "source_id": source_id, "weight": weight, "mode": mode}


async def _register_style_fixture(
    store: InMemoryPipelineStore,
    resolver: _ScopedStyleResolver,
    scope: ScopeContext,
    *,
    source_type: str = "asset",
    source_id: str = "ast_style_00000001",
    checksum: str = "a" * 64,
    asset_id: str | None = None,
    asset_checksum: str | None = None,
) -> tuple[Any, Any, Any]:
    """Register pattern/identity/source rows needed by a style plan."""

    pattern = await store.register_source(scope, "pattern", "ptv_pipeline_0001", "d" * 64)
    identity = await store.register_source(scope, "identity", "idv_pipeline_0001", "e" * 64)
    resolver.set(
        scope,
        source_type,
        source_id,
        checksum,
        asset_id=asset_id,
        asset_checksum=asset_checksum,
    )
    # The in-memory source registry mirrors the durable registry.  The style
    # resolver remains authoritative for the backing Asset projection.
    await store.register_source(scope, source_type, source_id, checksum)
    if asset_id is not None and asset_id != source_id:
        await store.register_source(scope, "asset", asset_id, asset_checksum or checksum)
    return pattern, identity, resolver


def test_reuse_02_browser_style_source_never_accepts_checksum() -> None:
    schema = json.loads((SCHEMA_ROOT / "pipeline-binding.schema.json").read_text(encoding="utf-8"))
    style_schema = schema["$defs"]["styleSource"]
    valid = {
        "source_type": "asset",
        "source_id": "ast_style_00000001",
        "weight": 0.6,
        "mode": "keep",
    }
    assert not list(Draft202012Validator(style_schema).iter_errors(valid))
    assert list(Draft202012Validator(style_schema).iter_errors({**valid, "checksum": "a" * 64}))
    assert list(Draft202012Validator(style_schema).iter_errors({**valid, "style_source_checksum": "a" * 64}))

    # The typed API request has the same fail-closed extra-field boundary.
    from apps.api.main import PipelineStyleSourceRequest

    PipelineStyleSourceRequest.model_validate(valid)
    with pytest.raises(ValidationError):
        PipelineStyleSourceRequest.model_validate({**valid, "checksum": "a" * 64})


def test_reuse_02_keep_pins_style_without_skipping_stage_one() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_keep_0001",
            checksum="a" * 64,
        )
        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "style_source": _style_source_payload("asset", "ast_style_keep_0001", mode="keep"),
            },
            idempotency_key="reuse-02-keep-plan-0001",
        )
        binding = _style_binding_document(plan)
        assert binding["style_source_type"] == "asset"
        assert binding["style_source_id"] == "ast_style_keep_0001"
        assert binding["style_source_checksum"] == "a" * 64
        assert binding["style_mode"] == "keep"

        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-02-keep-run-0001",
            execute=True,
        )
        assert _style_binding_document(run) == binding
        stage_one, stage_two, stage_three = run.stage_runs
        assert stage_one.status == "succeeded"
        assert stage_one.skipped is False
        assert stage_one.attempt == 1
        assert stage_one.output_refs
        assert any(
            getattr(ref, "ref_id", None) == "ast_style_keep_0001"
            and getattr(ref, "checksum", None) == "a" * 64
            for ref in stage_one.input_refs
        )
        assert stage_one.manifest is not None
        assert _style_binding_document(stage_one.manifest) == binding
        assert stage_two.status == "succeeded"
        assert stage_three.status == "succeeded"
        assert not any(getattr(ref, "ref_id", None) == "ast_style_keep_0001" for ref in stage_two.input_refs)
        assert not any(getattr(ref, "ref_id", None) == "ast_style_keep_0001" for ref in stage_three.input_refs)

    asyncio.run(scenario())


def test_reuse_02_change_propagates_same_resolved_binding_downstream() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="output_version",
            source_id="outv_style_change_0001",
            checksum="b" * 64,
            asset_id="ast_style_backing_0001",
            asset_checksum="b" * 64,
        )
        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "style_source": _style_source_payload(
                    "output_version", "outv_style_change_0001", weight=0.4, mode="change"
                ),
            },
            idempotency_key="reuse-02-change-plan-0001",
        )
        expected = _style_binding_document(plan)
        assert expected == {
            "style_source_type": "output_version",
            "style_source_id": "outv_style_change_0001",
            "style_source_checksum": "b" * 64,
            "style_asset_id": "ast_style_backing_0001",
                "style_asset_checksum": "b" * 64,
            "style_weight": 0.4,
            "style_mode": "change",
        }
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-02-change-run-0001",
            execute=True,
        )
        assert _style_binding_document(run) == expected
        assert all(stage.status == "succeeded" for stage in run.stage_runs)
        for stage in run.stage_runs:
            assert _style_binding_document(stage) == expected
            assert stage.manifest is not None
            assert _style_binding_document(stage.manifest) == expected
            assert any(
                getattr(ref, "ref_id", None) == expected["style_source_id"]
                and getattr(ref, "checksum", None) == expected["style_source_checksum"]
                for ref in stage.input_refs
            )

    asyncio.run(scenario())


def test_reuse_02_composition_keep_and_style_source_fail_closed() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(composition_source_resolver=resolver, style_source_resolver=resolver)
        pattern, _identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_conflict_0001",
            checksum="a" * 64,
        )
        resolver.set(scope, "asset", "ast_composition_keep_0001", "d" * 64)
        await store.register_source(scope, "asset", "ast_composition_keep_0001", "d" * 64)
        with pytest.raises((InvalidPipelineInput, ValueError)):
            await store.create_pipeline(
                scope,
                {
                    "pattern_ref": pattern.model_dump(mode="json"),
                    "composition_source": {
                        "source_type": "asset",
                        "source_id": "ast_composition_keep_0001",
                        "weight": 1.0,
                        "mode": "keep",
                    },
                    "style_source": _style_source_payload("asset", "ast_style_conflict_0001", mode="keep"),
                },
                idempotency_key="reuse-02-conflict-plan-0001",
            )
        assert not store.plans

    asyncio.run(scenario())


def test_reuse_02_asset_output_pattern_resolve_server_checksum() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, _identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_asset_0001",
            checksum="a" * 64,
        )
        resolver.set(scope, "output_version", "outv_style_output_0001", "b" * 64, asset_id="ast_style_output_0001", asset_checksum="b" * 64)
        await store.register_source(scope, "output_version", "outv_style_output_0001", "b" * 64)
        await store.register_source(scope, "asset", "ast_style_output_0001", "b" * 64)
        resolver.set(scope, "pattern_version", "ptv_style_pattern_0001", "d" * 64, asset_id="ast_style_pattern_0001", asset_checksum="e" * 64)
        await store.register_source(scope, "pattern_version", "ptv_style_pattern_0001", "d" * 64)
        await store.register_source(scope, "asset", "ast_style_pattern_0001", "e" * 64)

        cases = (
            ("asset", "ast_style_asset_0001", "a" * 64, None, None),
            ("output_version", "outv_style_output_0001", "b" * 64, "ast_style_output_0001", "b" * 64),
            ("pattern_version", "ptv_style_pattern_0001", "d" * 64, "ast_style_pattern_0001", "e" * 64),
        )
        for index, (source_type, source_id, source_checksum, asset_id, asset_checksum) in enumerate(cases, 1):
            plan = await store.create_pipeline(
                scope,
                {
                    "pattern_ref": pattern.model_dump(mode="json"),
                    "style_source": _style_source_payload(source_type, source_id),
                },
                idempotency_key=f"reuse-02-resolve-plan-{index:04d}",
            )
            binding = _style_binding_document(plan)
            assert binding["style_source_checksum"] == source_checksum
            assert binding["style_asset_id"] == (asset_id or source_id)
            assert binding["style_asset_checksum"] == (asset_checksum or source_checksum)

    asyncio.run(scenario())


def test_reuse_02_stale_missing_and_source_mutation_fail_before_execution() -> None:
    async def scenario() -> None:
        for index, mutation in enumerate(("stale", "missing", "mutation"), 1):
            scope = _scope(chr(ord("a") + index))
            resolver = _ScopedStyleResolver()
            store = InMemoryPipelineStore(style_source_resolver=resolver)
            pattern, identity, _ = await _register_style_fixture(
                store,
                resolver,
                scope,
                source_type="asset",
                source_id=f"ast_style_stale_{index:04d}",
                checksum="a" * 64,
            )
            plan = await store.create_pipeline(
                scope,
                {
                    "pattern_ref": pattern.model_dump(mode="json"),
                    "style_source": _style_source_payload("asset", f"ast_style_stale_{index:04d}", mode="keep"),
                },
                idempotency_key=f"reuse-02-stale-plan-{index:04d}",
            )
            source_id = f"ast_style_stale_{index:04d}"
            if mutation == "missing":
                resolver.remove(scope, "asset", source_id)
            else:
                resolver.set(scope, "asset", source_id, ("b" if mutation == "stale" else "c") * 64)

            invocations = 0
            original_complete = store._complete_stage_unchecked

            async def counted_complete(
                *args: Any,
                _original_complete: Any = original_complete,
                **kwargs: Any,
            ) -> Any:
                nonlocal invocations
                invocations += 1
                return await _original_complete(*args, **kwargs)

            store._complete_stage_unchecked = counted_complete  # type: ignore[method-assign]
            with pytest.raises(StaleInputError):
                await store.create_run(
                    scope,
                    plan.pipeline_id,
                    identity_ref=identity,
                    idempotency_key=f"reuse-02-stale-run-{index:04d}",
                    execute=True,
                )
            assert invocations == 0
            assert not store.runs

    asyncio.run(scenario())


def test_reuse_02_cross_scope_source_is_not_observable() -> None:
    async def scenario() -> None:
        owner = _scope("a")
        foreign = _scope("b")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        owner_pattern, _owner_identity, _ = await _register_style_fixture(
            store,
            resolver,
            owner,
            source_type="asset",
            source_id="ast_style_scoped_0001",
            checksum="a" * 64,
        )
        foreign_pattern = await store.register_source(foreign, "pattern", "ptv_pipeline_0001", "d" * 64)
        await store.register_source(foreign, "identity", "idv_pipeline_0001", "e" * 64)
        owner_plan = await store.create_pipeline(
            owner,
            {
                "pattern_ref": owner_pattern.model_dump(mode="json"),
                "style_source": _style_source_payload("asset", "ast_style_scoped_0001"),
            },
            idempotency_key="reuse-02-scope-owner-0001",
        )
        with pytest.raises((PipelineNotFound, InvalidPipelineInput, ValueError, ScopeViolation)):
            await store.create_pipeline(
                foreign,
                {
                    "pattern_ref": foreign_pattern.model_dump(mode="json"),
                    "style_source": _style_source_payload("asset", "ast_style_scoped_0001"),
                },
                idempotency_key="reuse-02-scope-foreign-0001",
            )
        with pytest.raises((PipelineNotFound, ScopeViolation)):
            await store.get_pipeline(foreign, owner_plan.pipeline_id)

    asyncio.run(scenario())


def test_reuse_02_resolved_style_binding_participates_in_plan_and_run_idempotency() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_idem_a001",
            checksum="a" * 64,
        )
        resolver.set(scope, "asset", "ast_style_idem_b001", "b" * 64)
        await store.register_source(scope, "asset", "ast_style_idem_b001", "b" * 64)
        plan_a_payload = {
            "pattern_ref": pattern.model_dump(mode="json"),
            "style_source": _style_source_payload("asset", "ast_style_idem_a001"),
        }
        plan_a = await store.create_pipeline(scope, plan_a_payload, idempotency_key="reuse-02-idem-plan-0001")
        assert await store.create_pipeline(scope, plan_a_payload, idempotency_key="reuse-02-idem-plan-0001") == plan_a
        with pytest.raises(IdempotencyConflict):
            await store.create_pipeline(
                scope,
                {
                    "pattern_ref": pattern.model_dump(mode="json"),
                    "style_source": _style_source_payload("asset", "ast_style_idem_b001"),
                },
                idempotency_key="reuse-02-idem-plan-0001",
            )

        run_a = await store.create_run(
            scope,
            plan_a.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-02-idem-run-0001",
            execute=False,
        )
        replay = await store.create_run(
            scope,
            plan_a.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-02-idem-run-0001",
            execute=False,
        )
        assert replay.pipeline_run_id == run_a.pipeline_run_id

        plan_b = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "style_source": _style_source_payload("asset", "ast_style_idem_b001"),
            },
            idempotency_key="reuse-02-idem-plan-0002",
        )
        run_b = await store.create_run(
            scope,
            plan_b.pipeline_id,
            identity_ref=identity,
            idempotency_key="reuse-02-idem-run-0001",
            execute=False,
        )
        assert run_b.request_checksum != run_a.request_checksum

    asyncio.run(scenario())


def test_reuse_02_style_change_invalidates_from_stage_one() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_invalidate_0001",
            checksum="a" * 64,
        )
        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": pattern.model_dump(mode="json"),
                "style_source": _style_source_payload("asset", "ast_style_invalidate_0001", mode="change"),
            },
            idempotency_key="reuse-02-invalid-plan-0001",
        )
        run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="reuse-02-invalid-run-0001")
        assert all(stage.status == "succeeded" for stage in run.stage_runs)
        resolver.set(scope, "asset", "ast_style_invalidate_0001", "b" * 64)
        receipt = await store.invalidate_for_change(scope, run.pipeline_run_id, change_type="style")
        assert receipt["from_stage"] == 1
        assert tuple(receipt["affected_stage_run_ids"]) == tuple(stage.stage_run_id for stage in run.stage_runs)
        assert tuple(run.invalidated_stage_indices) == (1, 2, 3)
        assert all(stage.status == "queued" for stage in run.stage_runs)
        assert all(not stage.output_refs and stage.manifest is None for stage in run.stage_runs)

    asyncio.run(scenario())


def test_reuse_02_style_binding_changes_composition_cache_key() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedStyleResolver()
        store = InMemoryPipelineStore(style_source_resolver=resolver)
        pattern, identity, _ = await _register_style_fixture(
            store,
            resolver,
            scope,
            source_type="asset",
            source_id="ast_style_cache_a001",
            checksum="a" * 64,
        )
        resolver.set(scope, "asset", "ast_style_cache_b001", "b" * 64)
        await store.register_source(scope, "asset", "ast_style_cache_b001", "b" * 64)
        plan_a = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json"), "style_source": _style_source_payload("asset", "ast_style_cache_a001")},
            idempotency_key="reuse-02-cache-plan-a001",
        )
        plan_b = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json"), "style_source": _style_source_payload("asset", "ast_style_cache_b001")},
            idempotency_key="reuse-02-cache-plan-b001",
        )
        run_a = await store.create_run(scope, plan_a.pipeline_id, identity_ref=identity, idempotency_key="reuse-02-cache-run-a001", execute=False)
        run_a_replay = await store.create_run(scope, plan_a.pipeline_id, identity_ref=identity, idempotency_key="reuse-02-cache-run-a002", execute=False)
        run_b = await store.create_run(scope, plan_b.pipeline_id, identity_ref=identity, idempotency_key="reuse-02-cache-run-b001", execute=False)
        key_a = store._composition_cache_key(scope, run_a)
        key_a_replay = store._composition_cache_key(scope, run_a_replay)
        key_b = store._composition_cache_key(scope, run_b)
        assert key_a[-1] == key_a_replay[-1]
        assert key_a[-1] != key_b[-1]

    asyncio.run(scenario())


def test_reuse_02_absent_style_preserves_existing_pipeline_semantics() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_pipeline_0001", "d" * 64)
        identity = await store.register_source(scope, "identity", "idv_pipeline_0001", "e" * 64)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-02-absent-plan-0001",
        )
        assert getattr(plan, "style_binding", None) is None
        assert plan.stage_contracts == default_stage_contracts()
        assert all(not any(str(key).startswith("style_") for key in stage.bindings) for stage in plan.stage_contracts)
        run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="reuse-02-absent-run-0001")
        assert all(stage.status == "succeeded" for stage in run.stage_runs)
        assert run.stage_runs[0].output_refs
        assert run.stage_runs[0].manifest is not None

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# REUSE-03 — selective Character Identity Version reuse
#
# ``identity_source`` is deliberately an intent-only browser payload.  The
# server resolves it to an immutable ``identity_binding`` containing the
# version checksum and every backing CAS Asset before a run is materialised.
# These tests use a scoped resolver fake so the same source id can safely be
# present in two tenants without leaking a checksum or an Asset reference.


class _ScopedIdentityResolver:
    """Server-side Identity Version resolver used by the REUSE-03 contract.

    The fake keeps readiness and backing Asset metadata explicit.  The
    production resolver is expected to derive the same projection from Core
    rows, but the pipeline boundary must not depend on a client-provided
    checksum or asset list.
    """

    def __init__(self) -> None:
        self.values: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, str, str]] = []

    @staticmethod
    def _key(scope: ScopeContext, source_id: str) -> tuple[str, str, str]:
        return scope.workspace_id, scope.project_id or "", source_id

    def set(
        self,
        scope: ScopeContext,
        source_id: str,
        checksum: str,
        *,
        backing_assets: tuple[tuple[str, str], ...] = (),
        status: str = "published",
        immutable: bool = True,
        ready: bool = True,
    ) -> None:
        assets = tuple(
            {"asset_id": asset_id, "checksum": asset_checksum}
            for asset_id, asset_checksum in backing_assets
        )
        # Include scope and readiness fields exactly as a Core adapter would;
        # no caller-facing path/credential values are accepted here.
        self.values[self._key(scope, source_id)] = {
            "source_ref": {
                "ref_type": "identity",
                "ref_id": source_id,
                "checksum": checksum,
            },
            "identity_version_ref": {
                "ref_type": "identity",
                "ref_id": source_id,
                "checksum": checksum,
            },
            "backing_assets": assets,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id or "",
            "status": status,
            "immutable": immutable,
            "ready": ready,
        }

    def remove(self, scope: ScopeContext, source_id: str) -> None:
        self.values.pop(self._key(scope, source_id), None)

    async def __call__(self, scope: ScopeContext, source_type: str, source_id: str) -> dict[str, Any]:
        self.calls.append((scope.workspace_id, scope.project_id or "", source_id))
        if source_type != "identity_version":
            raise PipelineNotFound(source_id)
        value = self.values.get(self._key(scope, source_id))
        if value is None:
            raise PipelineNotFound(source_id)
        return copy.deepcopy(value)


def _identity_binding_document(value: Any) -> dict[str, Any]:
    """Return a canonical server-owned Identity binding projection."""

    candidate = getattr(value, "identity_binding", None)
    if candidate is None and hasattr(value, "manifest") and value.manifest is not None:
        candidate = getattr(value.manifest, "identity_binding", None)
    if candidate is None and hasattr(value, "contract"):
        candidate = getattr(value.contract, "identity_binding", None)
        if candidate is None:
            raw = getattr(value.contract, "bindings", {})
            candidate = {key: item for key, item in raw.items() if str(key).startswith("identity_")}
    if candidate is None:
        raise AssertionError("identity binding is missing from the public projection")
    if hasattr(candidate, "model_dump"):
        candidate = candidate.model_dump(mode="json")
    assert isinstance(candidate, dict) and candidate
    return dict(candidate)


def _identity_source_document(value: Any) -> dict[str, Any]:
    candidate = getattr(value, "identity_source", None)
    if candidate is None:
        raise AssertionError("identity source is missing from the public projection")
    if hasattr(candidate, "model_dump"):
        candidate = candidate.model_dump(mode="json")
    assert isinstance(candidate, dict)
    return dict(candidate)


def _identity_source_payload(source_id: str, *, mode: str = "change") -> dict[str, Any]:
    return {"source_type": "identity_version", "source_id": source_id, "mode": mode}


async def _register_identity_fixture(
    store: InMemoryPipelineStore,
    resolver: _ScopedIdentityResolver,
    scope: ScopeContext,
    *,
    source_id: str = "idv_identity_a001",
    checksum: str = "a" * 64,
    backing_assets: tuple[tuple[str, str], ...] = (("ast_identity_a001", "b" * 64),),
    status: str = "published",
    immutable: bool = True,
    ready: bool = True,
) -> tuple[Any, Any]:
    """Register the pattern and one server-resolved Identity Version."""

    pattern = await store.register_source(scope, "pattern", "ptv_identity_0001", "d" * 64)
    resolver.set(
        scope,
        source_id,
        checksum,
        backing_assets=backing_assets,
        status=status,
        immutable=immutable,
        ready=ready,
    )
    # Keep the in-memory source registry in sync with the adapter projection;
    # the resolver remains authoritative for the identity binding itself.
    await store.register_source(scope, "identity", source_id, checksum)
    for asset_id, asset_checksum in backing_assets:
        await store.register_source(scope, "asset", asset_id, asset_checksum)
    return pattern, await store.register_source(scope, "identity", source_id, checksum)


def _identity_store(resolver: _ScopedIdentityResolver) -> InMemoryPipelineStore:
    """Construct a store through the explicit REUSE-03 resolver seam."""

    # The named argument is part of the contract; keeping this helper in one
    # place makes failures obvious if a future store accidentally drops it.
    return InMemoryPipelineStore(identity_source_resolver=resolver)  # type: ignore[call-arg]


def test_reuse03_identity_source_accepts_id_only_and_server_pins_binding() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, _identity = await _register_identity_fixture(store, resolver, scope)
        source_id = "idv_identity_a001"
        run = await store.create_run(
            scope,
            (await store.create_pipeline(
                scope,
                {"pattern_ref": pattern.model_dump(mode="json")},
                idempotency_key="reuse-03-id-only-plan-0001",
            )).pipeline_id,
            identity_source=_identity_source_payload(source_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-id-only-run-0001",
            execute=False,
        )
        assert _identity_source_document(run) == _identity_source_payload(source_id)
        binding = _identity_binding_document(run)
        assert binding["source_type"] == "identity_version"
        assert binding["identity_version_id"] == source_id
        assert binding["identity_version_checksum"] == "a" * 64
        assert binding["workspace_id"] == scope.workspace_id
        assert binding["project_id"] == scope.project_id
        assert binding["ready"] is True
        assert binding["binding_checksum"]
        assert binding["backing_assets"] == [{"asset_id": "ast_identity_a001", "checksum": "b" * 64}]
        # ``identity_ref`` remains a derived compatibility view, not the
        # browser authority used to create the run.
        assert run.identity_ref.ref_id == source_id
        assert run.identity_ref.checksum == "a" * 64

    asyncio.run(scenario())


def test_reuse03_identity_binding_preserves_transport_and_source_roles() -> None:
    binding = PipelineIdentityBinding(
        identity_version_id="idv_identity_roles_0001",
        identity_version_checksum="a" * 64,
        backing_assets=(
            PipelineIdentityAssetBinding(
                asset_id="ast_identity_face_0001",
                checksum="b" * 64,
                role="reference",
                source_role="face",
            ),
            PipelineIdentityAssetBinding(
                asset_id="ast_identity_mask_0001",
                checksum="c" * 64,
                role="mask",
                source_role="mask",
            ),
            PipelineIdentityAssetBinding(
                asset_id="ast_identity_lora_0001",
                checksum="d" * 64,
                role="lora",
                source_role=None,
            ),
        ),
        workspace_id="wsp_identity_roles_0001",
        project_id="prj_identity_roles_0001",
    )
    assets = binding.model_dump(mode="json")["backing_assets"]
    by_id = {item["asset_id"]: item for item in assets}
    assert by_id["ast_identity_face_0001"].get("role", "reference") == "reference"
    assert by_id["ast_identity_face_0001"]["source_role"] == "face"
    assert by_id["ast_identity_mask_0001"]["role"] == "mask"
    assert by_id["ast_identity_lora_0001"]["role"] == "lora"
    assert "source_role" not in by_id["ast_identity_lora_0001"]
    assert {ref.ref_id: ref.role for ref in binding.backing_asset_refs} == {
        "ast_identity_face_0001": "identity_asset",
        "ast_identity_mask_0001": "identity_mask",
        "ast_identity_lora_0001": "identity_lora",
    }


def test_reuse03_identity_source_rejects_browser_authority_fields() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, _identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-authority-plan-0001",
        )
        unsafe = _identity_source_payload("idv_identity_a001")
        unsafe.update(
            {
                "checksum": "a" * 64,
                "identity_version_checksum": "a" * 64,
                "backing_assets": [{"asset_id": "ast_identity_a001", "checksum": "b" * 64}],
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "binding_checksum": "c" * 64,
            }
        )
        from generation_studio.pipeline import PipelineIdentitySource

        with pytest.raises((ValidationError, InvalidPipelineInput, ValueError)):
            PipelineIdentitySource.model_validate(unsafe)
        with pytest.raises((ValidationError, InvalidPipelineInput, ValueError)):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_source=unsafe,  # type: ignore[call-arg]
                idempotency_key="reuse-03-authority-run-0001",
                execute=False,
            )
        assert not store.runs

    asyncio.run(scenario())


def test_reuse03_root_keep_is_rejected() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, _identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-root-keep-plan-0001",
        )
        with pytest.raises((InvalidPipelineInput, ValueError)):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_source=_identity_source_payload("idv_identity_a001", mode="keep"),  # type: ignore[call-arg]
                idempotency_key="reuse-03-root-keep-run-0001",
                execute=False,
            )
        assert not store.runs

    asyncio.run(scenario())


def test_reuse03_keep_requires_same_parent_identity_binding() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity_a = await _register_identity_fixture(store, resolver, scope)
        identity_b = "idv_identity_b001"
        resolver.set(scope, identity_b, "c" * 64, backing_assets=(("ast_identity_b001", "d" * 64),))
        await store.register_source(scope, "identity", identity_b, "c" * 64)
        await store.register_source(scope, "asset", "ast_identity_b001", "d" * 64)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-keep-parent-plan-0001",
        )
        parent = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity_a.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-keep-parent-run-0001",
            execute=False,
        )
        child = await store.rerun_from_stage(
            scope,
            parent.pipeline_run_id,
            stage_index=2,
            identity_source=_identity_source_payload(identity_a.ref_id, mode="keep"),  # type: ignore[call-arg]
            idempotency_key="reuse-03-keep-same-child-0001",
            execute=False,
        )
        assert _identity_binding_document(child) == _identity_binding_document(parent)
        assert child.identity_ref == parent.identity_ref
        with pytest.raises((InvalidPipelineInput, ValueError, StaleInputError)):
            await store.rerun_from_stage(
                scope,
                parent.pipeline_run_id,
                stage_index=2,
                identity_source=_identity_source_payload(identity_b, mode="keep"),  # type: ignore[call-arg]
                idempotency_key="reuse-03-keep-different-child-0001",
                execute=False,
            )

    asyncio.run(scenario())


def test_reuse03_character_change_preserves_stage_one_and_rebuilds_downstream() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity_a = await _register_identity_fixture(store, resolver, scope)
        identity_b = "idv_identity_b002"
        resolver.set(scope, identity_b, "c" * 64, backing_assets=(("ast_identity_b002", "d" * 64),))
        await store.register_source(scope, "identity", identity_b, "c" * 64)
        await store.register_source(scope, "asset", "ast_identity_b002", "d" * 64)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-character-change-plan-0001",
        )
        parent = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity_a.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-character-change-parent-0001",
            execute=True,
        )
        stage_one = parent.stage_runs[0]
        assert stage_one.output_refs
        stage_one_token = (stage_one.stage_run_id, stage_one.manifest_id)
        stage_one_output = stage_one.output_refs[0]
        child = await store.rerun_from_stage(
            scope,
            parent.pipeline_run_id,
            stage_index=2,
            identity_source=_identity_source_payload(identity_b, mode="change"),  # type: ignore[call-arg]
            idempotency_key="reuse-03-character-change-child-0001",
            execute=True,
        )
        child_stage_one = child.stage_runs[0]
        assert (child_stage_one.stage_run_id, child_stage_one.manifest_id) == stage_one_token
        assert child_stage_one.output_refs[0].output_id == stage_one_output.output_id
        assert child_stage_one.output_refs[0].checksum == stage_one_output.checksum
        assert child_stage_one.output_refs[0].asset_id == stage_one_output.asset_id
        assert child.stage_runs[1].stage_run_id != parent.stage_runs[1].stage_run_id
        assert child.stage_runs[2].stage_run_id != parent.stage_runs[2].stage_run_id
        assert child.stage_runs[1].output_refs[0].checksum != parent.stage_runs[1].output_refs[0].checksum
        assert child.stage_runs[2].output_refs[0].checksum != parent.stage_runs[2].output_refs[0].checksum

    asyncio.run(scenario())


def test_reuse03_composition_change_with_identity_keep_starts_stage_one() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-composition-change-plan-0001",
        )
        parent = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-composition-change-parent-0001",
            execute=True,
        )
        child = await store.rerun_from_stage(
            scope,
            parent.pipeline_run_id,
            stage_index=1,
            identity_source=_identity_source_payload(identity.ref_id, mode="keep"),  # type: ignore[call-arg]
            idempotency_key="reuse-03-composition-change-child-0001",
            execute=False,
        )
        assert child.invalidation_from_stage == 1
        assert child.invalidated_stage_indices == (1, 2, 3)
        assert _identity_binding_document(child) == _identity_binding_document(parent)
        assert child.identity_ref == parent.identity_ref
        assert child.stage_runs[0].stage_run_id != parent.stage_runs[0].stage_run_id

    asyncio.run(scenario())


def test_reuse03_identity_change_cannot_rerun_repair_only() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity_a = await _register_identity_fixture(store, resolver, scope)
        identity_b = "idv_identity_b003"
        resolver.set(scope, identity_b, "c" * 64, backing_assets=(("ast_identity_b003", "d" * 64),))
        await store.register_source(scope, "identity", identity_b, "c" * 64)
        await store.register_source(scope, "asset", "ast_identity_b003", "d" * 64)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-repair-only-plan-0001",
        )
        parent = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity_a.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-repair-only-parent-0001",
            execute=False,
        )
        with pytest.raises((InvalidPipelineInput, ValueError)):
            await store.rerun_from_stage(
                scope,
                parent.pipeline_run_id,
                stage_index=3,
                identity_source=_identity_source_payload(identity_b, mode="change"),  # type: ignore[call-arg]
                idempotency_key="reuse-03-repair-only-child-0001",
                execute=False,
            )

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("status", "immutable", "ready"),
    [
        ("archived", True, True),
        ("draft", True, True),
        ("published", False, True),
        ("published", True, False),
    ],
)
def test_reuse03_identity_source_rejects_archived_draft_mutable_or_not_ready(
    status: str,
    immutable: bool,
    ready: bool,
) -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, _identity = await _register_identity_fixture(
            store,
            resolver,
            scope,
            source_id="idv_identity_invalid_0001",
            status=status,
            immutable=immutable,
            ready=ready,
        )
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key=f"reuse-03-invalid-plan-{status}-{int(immutable)}-{int(ready)}",
        )
        with pytest.raises((InvalidPipelineInput, ValueError, StaleInputError)):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_source=_identity_source_payload("idv_identity_invalid_0001"),  # type: ignore[call-arg]
                idempotency_key=f"reuse-03-invalid-run-{status}-{int(immutable)}-{int(ready)}",
                execute=False,
            )
        assert not store.runs

    asyncio.run(scenario())


def test_reuse03_backing_asset_mutation_is_stale_before_provider_side_effect() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-backing-mutation-plan-0001",
        )
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-backing-mutation-run-0001",
            execute=False,
        )
        # Complete Stage 1, then mutate the backing Asset before Stage 2 can
        # claim a lease.  No executor/output side effect may occur.
        worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
        stage_one = run.stage_runs[0]
        lease_one = await store.claim_stage(worker_scope, stage_one.stage_run_id, "wrk_identity_a001")
        await store.complete_stage(worker_scope, stage_one.stage_run_id, lease_one.lease_owner or "", lease_one.fencing_token)
        resolver.set(scope, identity.ref_id, "a" * 64, backing_assets=(("ast_identity_a001", "f" * 64),))
        invocations = 0
        original_make_output = store._make_output

        def counted_make_output(*args: Any, **kwargs: Any) -> Any:
            nonlocal invocations
            invocations += 1
            return original_make_output(*args, **kwargs)

        store._make_output = counted_make_output  # type: ignore[method-assign]
        stage_two = run.stage_runs[1]
        with pytest.raises(StaleInputError):
            await store.claim_stage(worker_scope, stage_two.stage_run_id, "wrk_identity_a002")
        assert invocations == 0
        assert stage_two.status == "quarantined"
        assert run.status == "quarantined"

    asyncio.run(scenario())


def test_reuse03_cross_scope_identity_source_does_not_leak() -> None:
    async def scenario() -> None:
        owner = _scope("a")
        foreign = _scope("b")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        owner_pattern, owner_identity = await _register_identity_fixture(store, resolver, owner)
        foreign_pattern = await store.register_source(foreign, "pattern", "ptv_identity_0001", "d" * 64)
        foreign_identity_id = "idv_identity_foreign_0001"
        resolver.set(foreign, foreign_identity_id, "f" * 64, backing_assets=(("ast_identity_foreign", "e" * 64),))
        await store.register_source(foreign, "identity", foreign_identity_id, "f" * 64)
        await store.register_source(foreign, "asset", "ast_identity_foreign", "e" * 64)
        owner_plan = await store.create_pipeline(
            owner,
            {"pattern_ref": owner_pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-scope-owner-plan-0001",
        )
        with pytest.raises((PipelineNotFound, ScopeViolation, InvalidPipelineInput, ValueError)):
            await store.create_run(
                foreign,
                owner_plan.pipeline_id,
                identity_source=_identity_source_payload(owner_identity.ref_id),  # type: ignore[call-arg]
                idempotency_key="reuse-03-scope-foreign-run-0001",
                execute=False,
            )
        foreign_plan = await store.create_pipeline(
            foreign,
            {"pattern_ref": foreign_pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-scope-foreign-plan-0001",
        )
        foreign_run = await store.create_run(
            foreign,
            foreign_plan.pipeline_id,
            identity_source=_identity_source_payload(foreign_identity_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-scope-foreign-run-0002",
            execute=False,
        )
        binding = _identity_binding_document(foreign_run)
        assert binding["identity_version_id"] == foreign_identity_id
        assert binding["identity_version_checksum"] == "f" * 64
        assert all(call[0:2] != (foreign.workspace_id, foreign.project_id) or call[2] != owner_identity.ref_id for call in resolver.calls)

    asyncio.run(scenario())


def test_reuse03_manifest_pins_identity_and_backing_assets() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-manifest-plan-0001",
        )
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-manifest-run-0001",
            execute=True,
        )
        expected = _identity_binding_document(run)
        for stage in run.stage_runs[1:]:
            assert stage.manifest is not None
            assert _identity_binding_document(stage.manifest) == expected
            execution_provenance = stage.manifest.execution_manifest.provenance
            if isinstance(execution_provenance, dict):
                assert execution_provenance.get("identity_binding") == expected

    asyncio.run(scenario())


def test_reuse03_identity_idempotency_uses_server_binding() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity_a = await _register_identity_fixture(store, resolver, scope)
        identity_b = "idv_identity_b004"
        resolver.set(scope, identity_b, "c" * 64, backing_assets=(("ast_identity_b004", "d" * 64),))
        await store.register_source(scope, "identity", identity_b, "c" * 64)
        await store.register_source(scope, "asset", "ast_identity_b004", "d" * 64)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-idem-plan-0001",
        )
        first = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity_a.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-idem-run-0001",
            execute=False,
        )
        replay = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity_a.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-idem-run-0001",
            execute=False,
        )
        assert replay.pipeline_run_id == first.pipeline_run_id
        with pytest.raises(IdempotencyConflict):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_source=_identity_source_payload(identity_b),  # type: ignore[call-arg]
                idempotency_key="reuse-03-idem-run-0001",
                execute=False,
            )

    asyncio.run(scenario())


def test_reuse03_claim_fence_and_stale_after_claim_have_zero_executor_side_effect() -> None:
    async def scenario() -> None:
        scope = _scope("a")
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern, identity = await _register_identity_fixture(store, resolver, scope)
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="reuse-03-fence-plan-0001",
        )
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source=_identity_source_payload(identity.ref_id),  # type: ignore[call-arg]
            idempotency_key="reuse-03-fence-run-0001",
            execute=False,
        )
        worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
        stage_one = run.stage_runs[0]
        lease_one = await store.claim_stage(worker_scope, stage_one.stage_run_id, "wrk_identity_f001")
        with pytest.raises(FencingError):
            await store.complete_stage(worker_scope, stage_one.stage_run_id, "wrk_identity_other", lease_one.fencing_token)
        await store.complete_stage(worker_scope, stage_one.stage_run_id, lease_one.lease_owner or "", lease_one.fencing_token)
        stage_two = run.stage_runs[1]
        lease_two = await store.claim_stage(worker_scope, stage_two.stage_run_id, "wrk_identity_f002")
        resolver.set(scope, identity.ref_id, "a" * 64, backing_assets=(("ast_identity_a001", "f" * 64),))
        invocations = 0
        original_make_output = store._make_output

        def counted_make_output(*args: Any, **kwargs: Any) -> Any:
            nonlocal invocations
            invocations += 1
            return original_make_output(*args, **kwargs)

        store._make_output = counted_make_output  # type: ignore[method-assign]
        with pytest.raises(StaleInputError):
            await store.complete_stage(worker_scope, stage_two.stage_run_id, lease_two.lease_owner or "", lease_two.fencing_token)
        assert invocations == 0
        assert stage_two.status == "quarantined"
        assert run.status == "quarantined"

    asyncio.run(scenario())
