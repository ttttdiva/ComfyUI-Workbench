"""Registry 動画出力スロットと同一 Run への保存。"""
import pytest

from apps.worker.runner import StudioWorker
from generation_studio.comfy import ComfyAdapterError
from tests.backend.test_image_cancel_ingest_guard import _pending_image_run


def history(*nodes):
    return {"outputs": {node: {"videos": [{"filename": node + ".mp4", "type": "output"}]} for node in nodes}}


def test_slots_use_registry_not_history_order():
    final, preview = StudioWorker._video_output_slots("prompt_1", history("14", "99", "21"), {"candidate_outputs": {"preview": "14", "final": "21"}})
    assert (final.node_id, preview.node_id) == ("21", "14")
    final, preview = StudioWorker._video_output_slots("prompt_1", history("21", "14"), {"candidate_outputs": {"preview": "14", "final": "21"}})
    assert (final.node_id, preview.node_id) == ("21", "14")


@pytest.mark.parametrize("nodes", [("14",), ("21",), ()])
def test_missing_output_fails(nodes):
    with pytest.raises(ComfyAdapterError):
        StudioWorker._video_output_slots("prompt_1", history(*nodes), {"candidate_outputs": {"preview": "14", "final": "21"}})


def test_same_node_and_legacy_single():
    final, preview = StudioWorker._video_output_slots("prompt_1", history("14"), {"candidate_outputs": {"preview": "14", "final": "14"}})
    assert final.node_id == "14" and preview is None
    final, preview = StudioWorker._video_output_slots("prompt_1", history("14"), None)
    assert final.node_id == "14" and preview is None


@pytest.mark.asyncio
@pytest.mark.parametrize("same", [False, True])
async def test_same_run_primary_and_preview(same):
    queue, scope, worker_scope, lease, manifest, primary = await _pending_image_run(purpose="image_generation", executor_kind="comfy")
    preview = {**primary, "asset_id": "ast_video_preview_01", "checksum": primary["checksum"] if same else "b" * 64, "role": "video_preview"}
    completed = await queue.ingest_output(worker_scope, lease, manifest, {**primary, "related_assets": [preview]})
    ids = completed.request_json["output_version_ids"]
    assert ids[0] == completed.output_version_id
    assert queue._output_versions[ids[0]].checksum == primary["checksum"]
    assert len(ids) == (1 if same else 2)
    if not same:
        assert queue._output_versions[ids[1]].checksum == preview["checksum"]
        assert queue._output_versions[ids[1]].run_id == lease.run_id
        assert queue._output_versions[ids[1]].provenance_json["role"] == "video_preview"


def test_nullable_preview_and_comfy_duplicate_media_entries():
    # Native VHS history repeats the identical MP4 in images and gifs.
    entry = {"filename": "same.mp4", "subfolder": "codex_validation", "type": "output"}
    repeated = {"outputs": {"14": {"images": [entry], "gifs": [dict(entry)]}}}
    final, preview = StudioWorker._video_output_slots("prompt_1", repeated,
        {"candidate_outputs": {"preview": None, "final": "14"}})
    assert final.filename == "same.mp4" and preview is None


@pytest.mark.parametrize("slots", [
    {"preview": "", "final": "14"}, {"preview": None, "final": None},
    {"preview": None, "final": "14", "untrusted": "99"}, {"final": "14"},
])
def test_invalid_slot_contract_fails(slots):
    with pytest.raises(ComfyAdapterError):
        StudioWorker._video_output_slots("prompt_1", history("14"), {"candidate_outputs": slots})


def test_two_distinct_videos_in_one_slot_fail_as_ambiguous():
    entry = {"filename": "one.mp4", "type": "output"}
    ambiguous = {"outputs": {"14": {"images": [entry], "gifs": [{**entry, "filename": "two.mp4"}]}}}
    with pytest.raises(ComfyAdapterError, match="ambiguous"):
        StudioWorker._video_output_slots("prompt_1", ambiguous,
            {"candidate_outputs": {"preview": None, "final": "14"}})
