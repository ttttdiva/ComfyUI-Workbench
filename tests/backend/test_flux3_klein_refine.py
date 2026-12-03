from __future__ import annotations

import base64
import io
import json
import subprocess
import threading
from pathlib import Path

import pytest
from generation_studio.flux3_klein_refine import (
    Flux3KleinDetection,
    Flux3KleinDetectorProcessError,
    Flux3KleinEditRequest,
    Flux3KleinRefineError,
    Flux3KleinRefineSettings,
    SubprocessFlux3KleinDetector,
    build_flux3_klein_soft_mask,
    default_flux3_klein_detector_command,
    refine_flux3_klein_image,
    refine_flux3_klein_image_async,
)
from PIL import Image, ImageDraw


def _png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def _source(*, rgba: bool = False) -> bytes:
    image = Image.new("RGBA" if rgba else "RGB", (64, 48))
    pixels = image.load()
    for y in range(image.height):
        for x in range(image.width):
            alpha = (x * 3 + y * 5) % 256 if rgba else 255
            pixels[x, y] = ((x * 7) % 256, (y * 11) % 256, (x + y * 2) % 256, alpha)
    return _png(image)


def _model_paths(tmp_path: Path) -> dict[str, str]:
    paths = {
        "face": tmp_path / "face_yolov8m.pt",
        "hand": tmp_path / "hand_yolov8s.pt",
    }
    for path in paths.values():
        path.write_bytes(b"synthetic-model")
    return {kind: str(path) for kind, path in paths.items()}


def _rgba(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGBA").copy()


def _solid_edit(request: Flux3KleinEditRequest, color: tuple[int, int, int, int]) -> bytes:
    with Image.open(io.BytesIO(request.crop_bytes)) as crop:
        result = Image.new("RGBA", crop.size, color)
    return _png(result)


def test_disabled_switches_do_not_call_callbacks_and_keep_source_bytes() -> None:
    source = _source()
    calls: list[str] = []

    def detector(_data: bytes, kind: str):
        calls.append(f"detect:{kind}")
        return [Flux3KleinDetection(kind=kind, bbox=(10, 10, 30, 30))]

    def edit(_request: Flux3KleinEditRequest) -> bytes:
        calls.append("edit")
        return b"never"

    result = refine_flux3_klein_image(source, detector=detector, edit_callback=edit)

    assert result.content == source
    assert result.changed is False
    assert result.applied_count == 0
    assert calls == []


def test_zero_detections_keep_original_bytes_exactly() -> None:
    source = _source()
    calls: list[str] = []

    def detector(_data: bytes, kind: str):
        calls.append(kind)
        return []

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "hand_enabled": True},
        detector=detector,
        edit_callback=lambda _request: b"never",
    )

    assert result.content == source
    assert result.mime_type == "image/png"
    assert result.applied_count == 0
    assert calls == ["face", "hand"]


def test_face_and_hand_switches_are_independent() -> None:
    source = _source()
    detected: list[str] = []
    edited: list[str] = []

    def detector(_data: bytes, kind: str):
        detected.append(kind)
        return [Flux3KleinDetection(kind=kind, bbox=(8, 8, 24, 24), detection_id=kind)]

    def edit(request: Flux3KleinEditRequest) -> bytes:
        edited.append(request.kind)
        return _solid_edit(request, (255, 20, 20, 255))

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "hand_enabled": False, "feather_px": 0},
        detector=detector,
        edit_callback=edit,
    )

    assert result.changed is True
    assert result.applied_count == 1
    assert detected == ["face"]
    assert edited == ["face"]


def test_bbox_is_crop_guard_and_fallback_mask_is_conservative_ellipse() -> None:
    source = _source()
    original = _rgba(source)
    bbox = (16, 12, 48, 36)

    def detector(_data: bytes, kind: str):
        return [Flux3KleinDetection(kind=kind, bbox=bbox)]

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "crop_padding_px": 8, "feather_px": 4},
        detector=detector,
        edit_callback=lambda request: _solid_edit(request, (240, 10, 10, 255)),
    )
    output = _rgba(result.content)

    # Padding and every pixel outside the detector box retain every channel.
    for y in range(output.height):
        for x in range(output.width):
            if not (bbox[0] <= x < bbox[2] and bbox[1] <= y < bbox[3]):
                assert output.getpixel((x, y)) == original.getpixel((x, y))
    # The fallback ellipse leaves the corners far below the solid Edit color,
    # proving that the bbox itself was never used as a rectangular hard mask.
    assert output.getpixel((16, 12)) != (240, 10, 10, 255)
    assert output.getpixel((32, 24))[0] > 220
    # Feathering produces a transition value at an edge rather than a hard
    # rectangle.  Search a deterministic edge strip for a partial blend.
    edge_values = [output.getpixel((x, 24))[0] for x in range(16, 23)]
    assert any(10 < value < 240 for value in edge_values)
    assert result.mask_sources == ("ellipse",)


def test_segmenter_mask_limits_edit_inside_bbox_and_is_reported() -> None:
    source = _source()
    original = _rgba(source)
    segmenter = Image.new("L", original.size, 0)
    ImageDraw.Draw(segmenter).ellipse((29, 20, 35, 27), fill=255)
    bbox = (10, 8, 54, 40)

    def detector(_data: bytes, kind: str):
        return [Flux3KleinDetection(kind=kind, bbox=bbox, mask=segmenter)]

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "feather_px": 0},
        detector=detector,
        edit_callback=lambda request: _solid_edit(request, (20, 220, 30, 255)),
    )
    output = _rgba(result.content)

    assert output.getpixel((32, 24)) == (20, 220, 30, 255)
    assert output.getpixel((12, 10)) == original.getpixel((12, 10))
    assert output.getpixel((8, 8)) == original.getpixel((8, 8))
    assert result.mask_sources == ("segmenter",)


def test_transparent_source_pixels_outside_segmenter_mask_are_preserved() -> None:
    source = _source(rgba=True)
    original = _rgba(source)
    segmenter = Image.new("L", original.size, 0)
    ImageDraw.Draw(segmenter).rectangle((30, 20, 36, 27), fill=255)

    result = refine_flux3_klein_image(
        source,
        settings={"hand_enabled": True, "feather_px": 0},
        detector=lambda _data, kind: [
            Flux3KleinDetection(kind=kind, bbox=(16, 10, 48, 38), mask=segmenter)
        ],
        edit_callback=lambda request: _solid_edit(request, (10, 30, 220, 255)),
    )
    output = _rgba(result.content)

    assert output.getpixel((18, 12)) == original.getpixel((18, 12))
    assert output.getpixel((63, 47)) == original.getpixel((63, 47))
    assert output.getpixel((33, 24)) == (10, 30, 220, 255)


def test_multiple_face_and_hand_detections_use_face_then_hand_order() -> None:
    source = _source()
    detector_calls: list[str] = []
    edit_calls: list[tuple[str, str | None]] = []
    colors = {
        "face-1": (220, 20, 20, 255),
        "face-2": (20, 220, 20, 255),
        "hand-1": (20, 20, 220, 255),
    }
    boxes = {
        "face-1": (4, 4, 16, 16),
        "face-2": (22, 4, 34, 16),
        "hand-1": (40, 28, 56, 44),
    }

    def detector(_data: bytes, kind: str):
        detector_calls.append(kind)
        if kind == "face":
            return [
                Flux3KleinDetection(kind=kind, bbox=boxes["face-1"], detection_id="face-1"),
                Flux3KleinDetection(kind=kind, bbox=boxes["face-2"], detection_id="face-2"),
            ]
        return [Flux3KleinDetection(kind=kind, bbox=boxes["hand-1"], detection_id="hand-1")]

    def edit(request: Flux3KleinEditRequest) -> bytes:
        edit_calls.append((request.kind, request.detection_id))
        return _solid_edit(request, colors[request.detection_id or ""])

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "hand_enabled": True, "feather_px": 0},
        detector=detector,
        edit_callback=edit,
    )

    assert detector_calls == ["face", "hand"]
    assert edit_calls == [("face", "face-1"), ("face", "face-2"), ("hand", "hand-1")]
    assert result.applied_kinds == ("face", "face", "hand")
    assert result.applied_count == 3


def test_invalid_bbox_is_rejected_and_invalid_detector_payload_fails_closed() -> None:
    with pytest.raises(ValueError, match="bbox"):
        Flux3KleinDetection(kind="face", bbox=(10, 10, 10, 20))

    source = _source()
    with pytest.raises(Flux3KleinRefineError, match="bbox"):
        refine_flux3_klein_image(
            source,
            settings={"face_enabled": True},
            detector=lambda _data, _kind: [{"bbox": (20, 20, 12, 30)}],
            edit_callback=lambda _request: b"never",
        )


def test_refine_pillow_decompression_bomb_is_image_input_too_large(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bomb(*_args, **_kwargs):
        raise Image.DecompressionBombWarning("synthetic oversized image")

    monkeypatch.setattr("generation_studio.flux3_klein_refine.Image.open", bomb)
    with pytest.raises(Flux3KleinRefineError) as error:
        refine_flux3_klein_image(b"synthetic-image")
    assert error.value.code == "image_input_too_large"


def test_enabled_refine_without_callbacks_is_visible_failure() -> None:
    with pytest.raises(Flux3KleinRefineError) as error:
        refine_flux3_klein_image(_source(), settings={"face_enabled": True})
    assert error.value.code == "callback_unavailable"


def test_enabled_detector_and_edit_failures_are_not_silent_noops() -> None:
    source = _source()

    def detector_failed(_data: bytes, _kind: str):
        raise RuntimeError("synthetic detector unavailable")

    with pytest.raises(Flux3KleinRefineError) as detector_error:
        refine_flux3_klein_image(
            source,
            settings={"face_enabled": True},
            detector=detector_failed,
            edit_callback=lambda _request: b"never",
        )
    assert detector_error.value.code == "detector_failed"

    def edit_failed(_request: Flux3KleinEditRequest) -> bytes:
        raise RuntimeError("synthetic official Edit unavailable")

    with pytest.raises(Flux3KleinRefineError) as edit_error:
        refine_flux3_klein_image(
            source,
            settings={"face_enabled": True},
            detector=lambda _data, kind: [
                Flux3KleinDetection(kind=kind, bbox=(10, 10, 30, 30))
            ],
            edit_callback=edit_failed,
        )
    assert edit_error.value.code == "edit_failed"


def test_edit_result_dimensions_are_normalized_before_composite() -> None:
    source = _source()
    original = _rgba(source)
    bbox = (18, 12, 46, 36)

    def changed_size_edit(request: Flux3KleinEditRequest) -> bytes:
        return _png(Image.new("RGBA", (2, 3), (200, 40, 80, 255)))

    result = refine_flux3_klein_image(
        source,
        settings={"face_enabled": True, "feather_px": 0},
        detector=lambda _data, kind: [Flux3KleinDetection(kind=kind, bbox=bbox)],
        edit_callback=changed_size_edit,
    )
    output = _rgba(result.content)

    assert output.size == original.size
    assert result.width == original.width
    assert result.height == original.height
    assert output.getpixel((32, 24)) == (200, 40, 80, 255)
    assert output.getpixel((0, 0)) == original.getpixel((0, 0))


def test_soft_mask_rejects_wrong_segmenter_dimensions() -> None:
    with pytest.raises(ValueError, match="dimensions"):
        build_flux3_klein_soft_mask(
            (64, 48),
            (8, 8, 30, 30),
            segmenter_mask=Image.new("L", (32, 24), 255),
        )


@pytest.mark.asyncio
async def test_async_callbacks_are_supported_without_model_or_detector_loading() -> None:
    source = _source()
    calls: list[str] = []

    async def detector(_data: bytes, kind: str):
        calls.append(f"detect:{kind}")
        return [Flux3KleinDetection(kind=kind, bbox=(12, 12, 32, 32))]

    async def edit(request: Flux3KleinEditRequest) -> bytes:
        calls.append("edit")
        return _solid_edit(request, (180, 40, 20, 255))

    result = await refine_flux3_klein_image_async(
        source,
        settings=Flux3KleinRefineSettings(face_enabled=True, feather_px=0),
        detector=detector,
        edit_callback=edit,
    )

    assert result.changed is True
    assert calls == ["detect:face", "edit"]


@pytest.mark.asyncio
async def test_async_refine_offloads_sync_detector_from_event_loop() -> None:
    source = _source()
    detector_threads: list[str] = []

    def detector(_data: bytes, kind: str):
        detector_threads.append(threading.current_thread().name)
        return [Flux3KleinDetection(kind=kind, bbox=(12, 12, 32, 32))]

    result = await refine_flux3_klein_image_async(
        source,
        settings={"face_enabled": True, "feather_px": 0},
        detector=detector,
        edit_callback=lambda request: _solid_edit(request, (180, 40, 20, 255)),
    )

    assert result.changed is True
    assert detector_threads
    assert detector_threads[0] != threading.current_thread().name


class _FakePipe:
    def __init__(self, payload: bytes = b"", *, chunk_size: int | None = None) -> None:
        self.payload = payload
        self.closed = False
        self.offset = 0
        self.chunk_size = chunk_size

    def write(self, value: bytes) -> int:
        self.payload = value
        return len(value)

    def close(self) -> None:
        self.closed = True

    def read(self, size: int) -> bytes:
        limit = size if self.chunk_size is None else min(size, self.chunk_size)
        chunk = self.payload[self.offset : self.offset + limit]
        self.offset += len(chunk)
        return chunk


class _FakePopen:
    def __init__(
        self,
        command,
        *,
        stdout_payload: bytes,
        seen: dict[str, object],
        stdout_chunk_size: int | None = None,
        **kwargs,
    ) -> None:
        seen["command"] = command
        seen.update(kwargs)
        self.stdin = _FakePipe()
        self.stdout = _FakePipe(stdout_payload, chunk_size=stdout_chunk_size)
        self.returncode = 0
        seen["stdin"] = self.stdin

    def poll(self) -> int:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9


def test_cpu_subprocess_detector_contract_uses_stdin_json_and_hidden_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen: dict[str, object] = {}
    mask_png = _png(Image.new("L", (64, 48), 0))
    models = _model_paths(tmp_path)

    def fake_popen(command, **kwargs):
        payload = {
            "schema": "flux3-klein-detector/v1",
            "kind": "face",
            "width": 64,
            "height": 48,
            "detections": [
                {
                    "kind": "face",
                    "bbox": [8, 9, 28, 30],
                    "confidence": 0.91,
                    "detection_id": "cpu-face-1",
                    "mask_png_base64": base64.b64encode(mask_png).decode("ascii"),
                }
            ]
        }
        return _FakePopen(
            command,
            stdout_payload=json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n",
            seen=seen,
            stdout_chunk_size=3,
            **kwargs,
        )

    monkeypatch.setattr("generation_studio.flux3_klein_refine.subprocess.Popen", fake_popen)
    detector = SubprocessFlux3KleinDetector(("portable-python", "bridge.py"), model_by_kind=models)
    source = _source()
    result = detector(source, "face")

    assert result[0].kind == "face"
    assert result[0].confidence == pytest.approx(0.91)
    assert result[0].mask == mask_png
    assert seen["command"] == [
        "portable-python",
        "bridge.py",
        "--kind",
        "face",
        "--model",
        models["face"],
        "--device",
        "cpu",
    ]
    assert seen["stdin"].payload == source
    assert seen["shell"] is False
    assert seen["creationflags"] == getattr(subprocess, "CREATE_NO_WINDOW", 0)


def test_cpu_subprocess_detector_rejects_unbounded_stdout_and_gpu_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with pytest.raises(Flux3KleinDetectorProcessError, match="CPU-only"):
        SubprocessFlux3KleinDetector(("python", "bridge.py", "--device", "cuda"))

    models = _model_paths(tmp_path)

    def fake_popen(command, **kwargs):
        return _FakePopen(command, stdout_payload=b"x" * 65, seen={}, **kwargs)

    monkeypatch.setattr("generation_studio.flux3_klein_refine.subprocess.Popen", fake_popen)
    detector = SubprocessFlux3KleinDetector(
        ("python", "bridge.py"),
        model_by_kind=models,
        max_output_bytes=64,
    )
    with pytest.raises(Flux3KleinDetectorProcessError, match="bounded"):
        detector(_source(), "hand")


@pytest.mark.parametrize(
    "payload, code",
    (
        (
            {
                "schema": "wrong/v1",
                "kind": "face",
                "width": 64,
                "height": 48,
                "detections": [],
            },
            "detector_schema_invalid",
        ),
        (
            {
                "schema": "flux3-klein-detector/v1",
                "kind": "hand",
                "width": 64,
                "height": 48,
                "detections": [],
            },
            "detector_kind_mismatch",
        ),
        (
            {
                "schema": "flux3-klein-detector/v1",
                "kind": "face",
                "width": 32,
                "height": 48,
                "detections": [],
            },
            "detector_dimensions_mismatch",
        ),
    ),
)
def test_cpu_subprocess_detector_validates_schema_kind_and_dimensions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: dict[str, object],
    code: str,
) -> None:
    models = _model_paths(tmp_path)
    monkeypatch.setattr(
        "generation_studio.flux3_klein_refine._bounded_process",
        lambda *_args, **_kwargs: (0, json.dumps(payload, separators=(",", ":")).encode() + b"\n"),
    )
    detector = SubprocessFlux3KleinDetector(("python", "bridge.py"), model_by_kind=models)
    with pytest.raises(Flux3KleinDetectorProcessError) as error:
        detector(_source(), "face")
    assert error.value.code == code


def test_cpu_subprocess_detector_rejects_extra_output_newlines(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models = _model_paths(tmp_path)
    payload = json.dumps(
        {
            "schema": "flux3-klein-detector/v1",
            "kind": "face",
            "width": 64,
            "height": 48,
            "detections": [],
        },
        separators=(",", ":"),
    ).encode()
    monkeypatch.setattr(
        "generation_studio.flux3_klein_refine._bounded_process",
        lambda *_args, **_kwargs: (0, payload + b"\n\n"),
    )
    detector = SubprocessFlux3KleinDetector(("python", "bridge.py"), model_by_kind=models)
    with pytest.raises(Flux3KleinDetectorProcessError) as error:
        detector(_source(), "face")
    assert error.value.code == "detector_output_newline_invalid"


def test_detector_returncode_two_is_contract_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models = _model_paths(tmp_path)
    monkeypatch.setattr(
        "generation_studio.flux3_klein_refine._bounded_process",
        lambda *_args, **_kwargs: (2, b"detector_contract_failed\n"),
    )
    detector = SubprocessFlux3KleinDetector(("python", "bridge.py"), model_by_kind=models)
    with pytest.raises(Flux3KleinDetectorProcessError) as error:
        detector(_source(), "face")
    assert error.value.code == "detector_contract_failed"


def test_detector_requires_absolute_face_and_hand_model_paths() -> None:
    with pytest.raises(Flux3KleinDetectorProcessError) as error:
        SubprocessFlux3KleinDetector(("python", "bridge.py"))
    assert error.value.code == "detector_model_unavailable"


def test_detector_revalidates_model_files_before_child_start(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models = _model_paths(tmp_path)
    detector = SubprocessFlux3KleinDetector(("python", "bridge.py"), model_by_kind=models)
    Path(models["face"]).unlink()
    monkeypatch.setattr(
        "generation_studio.flux3_klein_refine.subprocess.Popen",
        lambda *_args, **_kwargs: pytest.fail("child must not start"),
    )
    with pytest.raises(Flux3KleinDetectorProcessError) as error:
        detector(_source(), "face")
    assert error.value.code == "detector_model_unavailable"


def test_default_detector_command_uses_portable_python_and_repo_bridge(
    tmp_path: Path,
) -> None:
    portable_python = tmp_path / "python_embeded" / "python.exe"
    portable_python.parent.mkdir()
    portable_python.write_bytes(b"synthetic-python")
    models = _model_paths(tmp_path)

    command = default_flux3_klein_detector_command(tmp_path)
    detector = SubprocessFlux3KleinDetector(
        model_by_kind=models,
        portable_root=tmp_path,
    )

    assert command == detector.command
    assert Path(command[0]).parts[-2:] == ("python_embeded", "python.exe")
    assert Path(command[1]).parts[-2:] == ("scripts", "flux3-klein-detect.py")
