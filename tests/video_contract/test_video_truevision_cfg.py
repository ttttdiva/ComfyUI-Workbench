"""Truevision CFG named-parameter and selector projection gates."""

from __future__ import annotations

import pytest
from generation_studio.local_video_adapters import LocalVideoAdapterId
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import (
    InMemoryVideoStore,
    VideoWorkflowSelector,
    VideoWorkflowUnavailable,
)


def _selector(
    *,
    controls: dict | None,
    adapter_id: LocalVideoAdapterId | str = LocalVideoAdapterId.WAN_TRUEVISION_I2V,
) -> VideoWorkflowSelector:
    adapter_value = adapter_id.value if isinstance(adapter_id, LocalVideoAdapterId) else adapter_id
    evidence = {
        "local_video_adapter_id": adapter_value,
        "local_video_adapter": {"video_adapter_id": adapter_value},
    }
    if controls is not None:
        evidence["local_sampling_controls"] = controls
    return VideoWorkflowSelector(
        selector_id="wsl_local_truevision_i2v",
        workflow_version_id="wfv_local_truevision_12345678",
        model_id="gmd_local_truevision_12345678",
        adapter_id=adapter_value,
        render_profile_id="rpf_local_truevision_12345678",
        evidence=evidence,
        verified=True,
    )


@pytest.mark.asyncio
async def test_truevision_selector_accepts_only_declared_cfg_values() -> None:
    store = InMemoryVideoStore(InMemoryRunQueue())
    selector = _selector(controls={"cfg": {"default": 8, "values": [1, 8]}})

    await store._validate_selection_controls(
        selector,
        {"named_parameters": [{"name": "cfg", "value": 1.0}]},
    )
    with pytest.raises(VideoWorkflowUnavailable, match="outside"):
        await store._validate_selection_controls(
            selector,
            {"named_parameters": [{"name": "cfg", "value": 2.0}]},
        )
    with pytest.raises(VideoWorkflowUnavailable, match="fixed"):
        await store._validate_selection_controls(
            selector,
            {"named_parameters": [{"name": "steps", "value": 4}]},
        )


@pytest.mark.asyncio
async def test_old_truevision_selector_rejects_cfg_request() -> None:
    store = InMemoryVideoStore(InMemoryRunQueue())
    with pytest.raises(VideoWorkflowUnavailable, match="unavailable"):
        await store._validate_selection_controls(
            _selector(controls=None),
            {"named_parameters": [{"name": "cfg", "value": 1.0}]},
        )


@pytest.mark.asyncio
async def test_non_truevision_selector_rejects_cfg_request() -> None:
    store = InMemoryVideoStore(InMemoryRunQueue())
    with pytest.raises(VideoWorkflowUnavailable, match="requires the Truevision"):
        await store._validate_selection_controls(
            _selector(controls=None, adapter_id=LocalVideoAdapterId.LTX23_I2V),
            {"named_parameters": [{"name": "cfg", "value": 1.0}]},
        )


@pytest.mark.asyncio
async def test_nonlocal_selector_keeps_existing_cfg_and_steps_named_parameters() -> None:
    store = InMemoryVideoStore(InMemoryRunQueue())
    await store._validate_selection_controls(
        _selector(controls=None, adapter_id="wad_generic_video"),
        {"named_parameters": [{"name": "cfg", "value": 7.0}, {"name": "steps", "value": 20}]},
    )
