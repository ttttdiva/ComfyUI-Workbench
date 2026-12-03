"""保存の副作用前ガード (write 境界・CAS 構成契約) の unit 受入。"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from generation_studio.domain import ScopeViolation
from generation_studio.drawing_plan import (
    DrawingPlanPayloadStore,
    DrawingPlanService,
    resolve_drawing_plan_cas_config,
)
from generation_studio.sequence import SequenceError
from generation_studio.storage import CasStorage

from tests.backend.test_drawing_plan import (
    _create_sequence,
    _document,
    _plan,
    _service,
)


class _CountingPayloadStore(DrawingPlanPayloadStore):
    """put 回数を数える payload store。"""

    def __init__(self, cas):
        super().__init__(cas)
        self.calls = 0

    def put(self, payload):
        self.calls += 1
        return super().put(payload)


class _ScopedService:
    """write 境界を持つ sequence service の fake。"""

    def __init__(self, inner, *, reject=False):
        self._inner = inner
        self._reject = reject

    def require_write(self):
        if self._reject:
            raise ScopeViolation("Sequence mutation requires editor access")

    def get(self, sequence_id):
        return self._inner.get(sequence_id)

    def update(self, sequence_id, payload):
        return self._inner.update(sequence_id, payload)


@pytest.mark.asyncio
async def test_viewer_service_save_rejected_before_any_cas_put(tmp_path):
    service = _service()
    sequence = _create_sequence(service)
    store = _CountingPayloadStore(CasStorage(tmp_path / "cas"))
    plans = DrawingPlanService(_ScopedService(service, reject=True), payload_store=store)
    with pytest.raises(ScopeViolation):
        await plans.save_source_snapshot(
            sequence.id, _document(), sequence_revision=sequence.revision
        )
    assert store.calls == 0
    with pytest.raises(ScopeViolation):
        await plans.save_drawing_plan(
            sequence.id, _plan(_document()), sequence_revision=sequence.revision
        )
    assert store.calls == 0
    assert service.get(sequence.id).revision == sequence.revision


@pytest.mark.asyncio
async def test_viewer_service_rejected_before_validation(tmp_path):
    service = _service()
    sequence = _create_sequence(service)
    store = _CountingPayloadStore(CasStorage(tmp_path / "cas"))
    plans = DrawingPlanService(_ScopedService(service, reject=True), payload_store=store)
    with pytest.raises(ScopeViolation):
        await plans.save_drawing_plan(
            sequence.id, {"schema": "nope"}, sequence_revision=sequence.revision
        )
    assert store.calls == 0


@pytest.mark.asyncio
async def test_editor_service_save_still_writes(tmp_path):
    service = _service()
    sequence = _create_sequence(service)
    store = _CountingPayloadStore(CasStorage(tmp_path / "cas"))
    plans = DrawingPlanService(_ScopedService(service, reject=False), payload_store=store)
    saved = await plans.save_source_snapshot(
        sequence.id, _document(), sequence_revision=sequence.revision
    )
    assert store.calls == 1
    assert saved["snapshot_sha256"] == _document()["snapshot_sha256"]


def test_cas_config_reports_unconfigured_temp_fallback(monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_CAS_ROOT", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    config = resolve_drawing_plan_cas_config()
    assert config.configured is False
    assert config.shared_root is None
    assert config.production_database is False
    assert config.mismatched is False
    assert config.root == Path(tempfile.gettempdir()) / "generation-studio-cas"


def test_cas_config_reports_configured_root(monkeypatch, tmp_path):
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path / "shared-cas"))
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    config = resolve_drawing_plan_cas_config()
    assert config.configured is True
    assert config.root == tmp_path / "shared-cas"
    assert config.mismatched is False


def test_cas_config_detects_mismatch_for_explicit_store(monkeypatch, tmp_path):
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path / "shared-cas"))
    other = DrawingPlanPayloadStore(CasStorage(tmp_path / "other-cas"))
    config = resolve_drawing_plan_cas_config(other)
    assert config.mismatched is True
    assert config.root == tmp_path / "other-cas"


def test_service_cas_config_property(tmp_path):
    service = _service()
    store = DrawingPlanPayloadStore(CasStorage(tmp_path / "explicit-cas"))
    plans = DrawingPlanService(service, payload_store=store)
    assert plans.cas_config.root == tmp_path / "explicit-cas"
    assert plans.cas_config.configured is True


@pytest.mark.asyncio
async def test_production_database_without_cas_root_refuses_save(monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_CAS_ROOT", raising=False)
    monkeypatch.setenv(
        "GENERATION_STUDIO_DATABASE_URL", "postgresql://127.0.0.1:1/core_contract_fixture"
    )
    service = _service()
    sequence = _create_sequence(service)
    plans = DrawingPlanService(service)
    assert plans.cas_config.production_database is True
    assert plans.cas_config.configured is False
    with pytest.raises(SequenceError, match="GENERATION_STUDIO_CAS_ROOT"):
        await plans.save_source_snapshot(
            sequence.id, _document(), sequence_revision=sequence.revision
        )
    with pytest.raises(SequenceError, match="GENERATION_STUDIO_CAS_ROOT"):
        _ = plans.payload_store


@pytest.mark.asyncio
async def test_mismatched_explicit_store_refuses_save_before_any_cas_put(monkeypatch, tmp_path):
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path / "shared-cas"))
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    service = _service()
    sequence = _create_sequence(service)
    store = _CountingPayloadStore(CasStorage(tmp_path / "other-cas"))
    plans = DrawingPlanService(service, payload_store=store)
    assert plans.cas_config.mismatched is True
    with pytest.raises(SequenceError, match="does not match"):
        await plans.save_source_snapshot(
            sequence.id, _document(), sequence_revision=sequence.revision
        )
    assert store.calls == 0
