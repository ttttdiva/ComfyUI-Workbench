from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from generation_studio.comfy import ComfyAdapterError, HttpComfyAdapter, OutputReference
from generation_studio.storage import CasStorage
from generation_studio.video_media import (
    DEFAULT_VIDEO_PROBE_POLICY,
    FAKE_VIDEO_BYTES,
    FAKE_VIDEO_POSTER_BYTES,
    VideoMediaError,
    VideoMetadataError,
    VideoOutputReference,
    VideoProbePolicy,
    build_video_lineage,
    extract_video_references,
    fake_video_fixture,
    ingest_video_output,
    probe_video_metadata,
    video_poster_entry,
)
from tests.fake_comfy import FakeComfyServer


def test_history_fixture_is_typed_and_reloads_without_provider_state() -> None:
    fixture = fake_video_fixture()
    references = VideoOutputReference.from_history(fixture.prompt_id, fixture.history)
    assert references == (fixture.reference,)
    # A reloaded history response has the same output identity even though no
    # in-process Comfy state is reused.
    reloaded = dict(fixture.history)
    assert VideoOutputReference.from_history(fixture.prompt_id, reloaded)[0].query_params() == {
        "filename": "fake-video.mp4",
        "subfolder": "",
        "type": "output",
    }
    assert fixture.metadata.checksum == hashlib.sha256(fixture.data).hexdigest()


@pytest.mark.parametrize("bad", ["../x.mp4", "/tmp/x.mp4", "C:/x.mp4", "x\\y.mp4", "x/../y.mp4"])
def test_video_reference_rejects_paths(bad: str) -> None:
    with pytest.raises(ValueError):
        VideoOutputReference("prompt-1", "1", bad)


def test_history_parser_accepts_videos_and_gifs_but_not_stills() -> None:
    history = {
        "prompt-1": {
            "outputs": {
                "1": {
                    "images": [{"filename": "preview.png", "type": "output"}],
                    "videos": [{"filename": "clip.webm", "type": "output"}],
                },
                "2": {
                    "gifs": [{"filename": "clip.mp4", "format": "video/mp4", "type": "output"}],
                },
            }
        }
    }
    refs = extract_video_references("prompt-1", history)
    assert [ref.filename for ref in refs] == ["clip.webm", "clip.mp4"]
    assert refs[0].mime_type == "video/webm"
    with pytest.raises(ComfyAdapterError):
        extract_video_references("prompt-1", {"outputs": {"1": {"videos": [{"filename": "../bad.mp4"}]}}})


def test_probe_validates_checksum_size_duration_audio_and_poster() -> None:
    fixture = fake_video_fixture()
    metadata = probe_video_metadata(
        fixture.data,
        fixture.metadata.to_storage_metadata(),
        policy=VideoProbePolicy(require_poster=True),
        poster_bytes=fixture.poster_bytes,
        probe_source="fixture",
    )
    assert metadata == fixture.metadata
    bad_checksum = dict(fixture.metadata.to_storage_metadata(), checksum="0" * 64)
    with pytest.raises(VideoMetadataError, match="checksum"):
        probe_video_metadata(fixture.data, bad_checksum, poster_bytes=fixture.poster_bytes, policy=VideoProbePolicy(require_poster=True))
    bad_size = dict(fixture.metadata.to_storage_metadata(), byte_size=len(fixture.data) + 1)
    with pytest.raises(VideoMetadataError, match="byte_size"):
        probe_video_metadata(fixture.data, bad_size, poster_bytes=fixture.poster_bytes, policy=VideoProbePolicy(require_poster=True))
    no_audio_metadata = dict(fixture.metadata.to_storage_metadata(), audio=None)
    with pytest.raises(VideoMetadataError, match="audio"):
        probe_video_metadata(fixture.data, no_audio_metadata, poster_bytes=fixture.poster_bytes, policy=VideoProbePolicy(require_poster=True))
    with pytest.raises(VideoMetadataError, match="poster"):
        probe_video_metadata(fixture.data, fixture.metadata.to_storage_metadata(), policy=VideoProbePolicy(require_poster=True))


def test_probe_policy_rejects_oversize_and_missing_duration() -> None:
    fixture = fake_video_fixture()
    with pytest.raises(VideoMetadataError, match="duration"):
        probe_video_metadata(
            fixture.data,
            {"mime_type": "video/mp4", "width": 1, "height": 1, "duration_ms": None, "has_audio": False},
        )
    with pytest.raises(VideoMetadataError, match="byte_size"):
        probe_video_metadata(
            fixture.data,
            fixture.metadata.to_storage_metadata(),
            policy=VideoProbePolicy(max_bytes=len(fixture.data) - 1),
            poster_bytes=fixture.poster_bytes,
        )


@pytest.mark.parametrize(
    ("mime", "payload"),
    [
        ("video/mp4", b"\x00\x00\x00\x08ftyp"),
        ("video/quicktime", b"\x00\x00\x00\x01ftyp"),
        ("video/webm", b"\x1a\x45\xdf\xa3\xff"),
        ("video/x-matroska", b"\x1a\x45\xdf\xa3\x81"),
        ("video/ogg", b"OggS\x01" + b"\x00" * 22),
        ("video/mpeg", b"\x00\x00\x01\x00"),
    ],
)
def test_probe_rejects_malformed_or_ambiguous_video_container(mime: str, payload: bytes) -> None:
    with pytest.raises(VideoMetadataError, match="container signature"):
        probe_video_metadata(
            payload,
            {
                "mime_type": mime,
                "width": 1,
                "height": 1,
                "duration_ms": 1,
                "has_audio": False,
            },
        )


def test_probe_policy_closes_mime_and_codec_allowlists() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        VideoProbePolicy(allowed_video_mime_types=frozenset({"video/x-untrusted"}))
    fixture = fake_video_fixture()
    bad_codec = dict(fixture.metadata.to_storage_metadata(), video_codec="shell-command")
    with pytest.raises(VideoMetadataError, match="codec"):
        probe_video_metadata(fixture.data, bad_codec)
    without_codec = dict(fixture.metadata.to_storage_metadata())
    without_codec.pop("video_codec", None)
    with pytest.raises(VideoMetadataError, match="codec is required"):
        probe_video_metadata(fixture.data, without_codec, policy=VideoProbePolicy(require_video_codec=True))


def test_probe_rejects_malformed_poster_even_when_checksum_matches() -> None:
    fixture = fake_video_fixture()
    # The PNG signature is present but IHDR is truncated/invalid.  Supplying
    # its actual checksum proves the failure is structural, not a checksum
    # mismatch.
    malformed = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x00"
    declared = dict(fixture.metadata.to_storage_metadata())
    declared["poster"] = {
        "checksum": hashlib.sha256(malformed).hexdigest(),
        "byte_size": len(malformed),
        "mime_type": "image/png",
    }
    with pytest.raises(VideoMetadataError, match="poster image signature"):
        probe_video_metadata(
            fixture.data,
            declared,
            policy=VideoProbePolicy(require_poster=True),
            poster_bytes=malformed,
            probe_source="fixture",
        )


def test_lineage_is_json_safe_and_rejects_paths_or_secrets(tmp_path: Path) -> None:
    with pytest.raises(VideoMediaError):
        build_video_lineage(
            run_id="../run",
            manifest_id="man_video_0001",
            prompt_id="prompt-video-0001",
        )
    with pytest.raises(VideoMediaError):
        build_video_lineage(
            run_id="run_video_0001",
            manifest_id="man_video_0001",
            prompt_id="prompt-video-0001",
            source_asset_ids=("asset_secret_token",),
        )
    lineage = build_video_lineage(
        run_id="run_video_0001",
        manifest_id="man_video_0001",
        prompt_id="prompt-video-0001",
        source_asset_ids=("ast_source_0001",),
    )
    assert isinstance(lineage["source_asset_ids"], list)
    with pytest.raises(VideoMediaError):
        # Ingest must apply the same projection check; callers cannot bypass
        # it by handing a raw mapping instead of build_video_lineage().
        ingest_video_output(
            CasStorage(tmp_path / "cas"),
            fake_video_fixture().data,
            fake_video_fixture().reference,
            fake_video_fixture().metadata,
            lineage={"path": "C:/private/video.mp4"},
        )
def test_video_ingest_keeps_cas_checksum_poster_and_source_lineage(tmp_path: Path) -> None:
    fixture = fake_video_fixture()
    storage = CasStorage(tmp_path)
    lineage = build_video_lineage(
        run_id="run_video_0001",
        manifest_id="man_video_0001",
        prompt_id=fixture.prompt_id,
        source_asset_ids=("ast_source_0001",),
        parent_asset_ids=("ast_parent_0001",),
        workflow_definition_id="wfd_video_0001",
        workflow_version_id="wfv_video_0001",
        attempt=2,
        retry_of="run_video_0000",
    )
    receipt = ingest_video_output(
        storage,
        fixture.data,
        fixture.reference,
        fixture.metadata,
        poster_bytes=fixture.poster_bytes,
        policy=VideoProbePolicy(require_poster=True),
        lineage=lineage,
    )
    assert receipt.video.checksum == fixture.metadata.checksum
    assert receipt.poster is not None
    assert storage.verify(receipt.video.storage_key, receipt.video.checksum)
    assert storage.verify(receipt.poster.storage_key, receipt.poster.checksum)
    assert receipt.video.metadata["media_kind"] == "video"
    assert receipt.video.provenance["run_id"] == "run_video_0001"
    assert all("\\" not in str(value) and "/" not in str(value) for value in lineage.values() if isinstance(value, str))


def test_video_ingest_notifies_orphan_reconciler_when_poster_publish_fails(tmp_path: Path) -> None:
    fixture = fake_video_fixture()

    class FailingPosterStorage(CasStorage):
        calls = 0

        def ingest(self, source, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated poster publish failure")
            return super().ingest(source, **kwargs)

    storage = FailingPosterStorage(tmp_path)
    observed: list[tuple[object, ...]] = []
    with pytest.raises(RuntimeError, match="poster publish"):
        ingest_video_output(
            storage,
            fixture.data,
            fixture.reference,
            fixture.metadata,
            poster_bytes=fixture.poster_bytes,
            orphan_cleanup=lambda objects: observed.append(objects),
        )
    assert len(observed) == 1
    assert len(observed[0]) == 1
    video_object = observed[0][0]
    assert getattr(video_object, "checksum", None) == fixture.metadata.checksum
    # The callback receives a durable CAS identity; it is responsible for
    # reference-aware reconciliation rather than an unsafe direct unlink.
    assert storage.verify(video_object.storage_key, video_object.checksum)


def test_video_poster_entry_accepts_native_comfy_first_frame_sibling() -> None:
    """DaSiWa/Comfy history may publish the poster beside the MP4 entry."""

    fixture = fake_video_fixture("fake-video-poster-sibling-01")
    history = {
        fixture.prompt_id: {
            "outputs": {
                fixture.reference.node_id: {
                    "gifs": [{
                        "filename": fixture.reference.filename,
                        "subfolder": "",
                        "type": "output",
                        "format": "video/mp4",
                    }],
                    "images": [{
                        "filename": "fake-video-poster-sibling-01-first-frame.png",
                        "subfolder": "",
                        "type": "output",
                        "format": "image/png",
                    }],
                }
            }
        }
    }
    poster = video_poster_entry(fixture.prompt_id, history, fixture.reference)
    assert poster is not None
    assert poster["filename"].endswith("-first-frame.png")


@pytest.mark.asyncio
async def test_fake_comfy_video_cancel_retry_and_history_reload() -> None:
    """The fake adapter lifecycle must never use a global interrupt for one run."""

    async with FakeComfyServer(delay_seconds=0.2) as fake:
        adapter = HttpComfyAdapter(fake.url)
        fixture = fake_video_fixture("fake-video-prompt-0002")
        first = await adapter.submit(
            {"media": "video", "filename": fixture.reference.filename, "fake_scenario": "delayed", "delay_seconds": 1.0},
            _manifest_stub("run_video_0002"),
        )
        await adapter.cancel(first.prompt_id)
        progress = await adapter.progress(first.prompt_id)
        assert progress.state == "cancelled"

        # Retry is a new provider prompt with the same typed output contract;
        # the worker will attach retry_of in the immutable lineage receipt.
        second = await adapter.submit(
            {"media": "video", "filename": fixture.reference.filename, "delay_seconds": 0.01},
            _manifest_stub("run_video_0003"),
        )
        await asyncio.sleep(0.3)
        history = await adapter.history(second.prompt_id)
        refs = VideoOutputReference.from_history(second.prompt_id, history)
        assert refs and fixture.reference.filename in refs[0].filename
        output = await adapter.fetch_output(
            OutputReference(
                refs[0].prompt_id,
                refs[0].node_id,
                refs[0].filename,
                refs[0].subfolder,
                refs[0].file_type,
            )
        )
        assert output.startswith(b"\x00\x00\x00\x18ftyp")


def _manifest_stub(run_id: str):
    from generation_studio.domain import ExecutionManifest, ScopeContext

    return ExecutionManifest(
        run_id=run_id,
        scope=ScopeContext(
            principal_id="prn_video_0001",
            session_id="ses_video_0001",
            workspace_id="wsp_video_0001",
            project_id="prj_video_0001",
            role="editor",
            policy_version=1,
        ),
        workflow_definition_id="wfd_video_0001",
        workflow_version_id="wfv_video_0001",
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="fake-video-test-v1",
        prompt="video fixture",
    )
