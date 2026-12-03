from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "flux3-klein-detect.py"


@pytest.fixture
def bridge() -> ModuleType:
    spec = importlib.util.spec_from_file_location("flux3_klein_detect_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _png() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (64, 48), (20, 30, 40)).save(output, format="PNG")
    return output.getvalue()


class _FakeModel:
    def __init__(self, boxes, confidences, calls: list[dict[str, object]]) -> None:
        self._boxes = boxes
        self._confidences = confidences
        self._calls = calls

    def predict(self, **kwargs):
        self._calls.append(kwargs)
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(xyxy=self._boxes, conf=self._confidences),
            )
        ]


def test_detect_image_bytes_validates_model_before_mock_yolo_load(bridge: ModuleType, tmp_path: Path) -> None:
    model_path = tmp_path / "face_yolov8m.pt"
    model_path.write_bytes(b"synthetic-model")
    factory_calls: list[str] = []
    predict_calls: list[dict[str, object]] = []

    def factory(path: str) -> _FakeModel:
        factory_calls.append(path)
        return _FakeModel([[8, 9, 28, 30]], [0.91], predict_calls)

    payload = bridge.detect_image_bytes(
        _png(),
        kind="face",
        model_path=model_path,
        device="cpu",
        yolo_factory=factory,
    )

    assert payload["schema"] == "flux3-klein-detector/v1"
    assert payload["kind"] == "face"
    assert payload["width"] == 64
    assert payload["height"] == 48
    assert payload["detections"] == [
        {
            "kind": "face",
            "bbox": [8.0, 9.0, 28.0, 30.0],
            "confidence": 0.91,
            "detection_id": "face-0",
        }
    ]
    assert factory_calls == [str(model_path.resolve())]
    assert predict_calls[0]["device"] == "cpu"
    assert predict_calls[0]["verbose"] is False
    assert predict_calls[0]["source"].size == (64, 48)

    encoded = bridge.encode_result(payload)
    assert json.loads(encoded) == payload
    assert len(encoded) <= bridge.MAX_OUTPUT_BYTES


@pytest.mark.parametrize(
    "model_name, model_bytes, message",
    (
        ("relative.pt", b"model", "absolute"),
        ("model.bin", b"model", "extension"),
        ("missing.pt", None, "unavailable"),
    ),
)
def test_model_path_contract_rejects_missing_or_non_pt_before_factory(
    bridge: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    model_bytes: bytes | None,
    message: str,
) -> None:
    if model_name.startswith("relative"):
        monkeypatch.chdir(tmp_path)
        path = Path(model_name)
    else:
        path = tmp_path / model_name
    if model_bytes is not None:
        path.write_bytes(model_bytes)
    called = False

    def factory(_path: str):
        nonlocal called
        called = True
        raise AssertionError("YOLO factory must not run")

    with pytest.raises(bridge.DetectorContractError, match=message):
        bridge.detect_image_bytes(
            _png(),
            kind="face",
            model_path=path,
            yolo_factory=factory,
        )
    assert called is False


def test_pillow_decompression_bomb_is_bounded_contract_error(
    bridge: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def bomb(*_args, **_kwargs):
        raise Image.DecompressionBombWarning("synthetic oversized image")

    monkeypatch.setattr(bridge.Image, "open", bomb)
    with pytest.raises(bridge.DetectorContractError) as error:
        bridge._decode_image(b"synthetic-image")
    assert error.value.code == "image_input_too_large"


def test_cpu_contract_rejects_non_cpu_without_factory_call(bridge: ModuleType, tmp_path: Path) -> None:
    model_path = tmp_path / "hand_yolov8s.pt"
    model_path.write_bytes(b"synthetic-model")
    with pytest.raises(bridge.DetectorContractError, match="device"):
        bridge.detect_image_bytes(
            _png(),
            kind="hand",
            model_path=model_path,
            device="cuda",
            yolo_factory=lambda _path: pytest.fail("YOLO factory must not run"),
        )


def test_ultralytics_environment_is_local_offline_and_no_autoinstall(
    bridge: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("YOLO_CONFIG_DIR", "YOLO_AUTOINSTALL", "YOLO_OFFLINE", "YOLO_VERBOSE"):
        monkeypatch.delenv(name, raising=False)

    bridge._configure_ultralytics_environment()

    config_dir = Path(bridge.os.environ["YOLO_CONFIG_DIR"])
    assert config_dir.parts[-2:] == (".runtime", "flux3-klein-detector")
    assert bridge.os.environ["YOLO_AUTOINSTALL"] == "false"
    assert bridge.os.environ["YOLO_OFFLINE"] == "true"
    assert bridge.os.environ["YOLO_VERBOSE"] == "false"


def test_model_size_upper_bound_is_checked_before_mock_yolo_load(
    bridge: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "face_yolov8m.pt"
    model_path.write_bytes(b"12345")
    monkeypatch.setattr(bridge, "MODEL_MAX_BYTES", 4)
    with pytest.raises(bridge.DetectorContractError, match="size"):
        bridge.detect_image_bytes(
            _png(),
            kind="face",
            model_path=model_path,
            yolo_factory=lambda _path: pytest.fail("YOLO factory must not run"),
        )


def test_detector_bounds_rows_and_uses_bbox_only_fallback_contract(
    bridge: ModuleType,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "hand_yolov8s.pt"
    model_path.write_bytes(b"synthetic-model")
    rows = [[float(i), 2.0, float(i + 10), 20.0] for i in range(200)]
    payload = bridge.detect_image_bytes(
        _png(),
        kind="hand",
        model_path=model_path,
        yolo_factory=lambda _path: _FakeModel(rows, [0.5] * len(rows), []),
    )

    assert len(payload["detections"]) == bridge.MAX_DETECTIONS
    assert all("mask_png_base64" not in row for row in payload["detections"])


def test_encode_result_counts_trailing_newline_in_output_limit(
    bridge: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bridge, "MAX_OUTPUT_BYTES", 4)
    with pytest.raises(bridge.DetectorContractError, match="bounded"):
        bridge.encode_result({"ok": 1})


def test_malformed_mock_yolo_result_is_visible_contract_failure(bridge: ModuleType, tmp_path: Path) -> None:
    model_path = tmp_path / "face_yolov8m.pt"
    model_path.write_bytes(b"synthetic-model")
    model = _FakeModel([[8, 9, 28, 30]], [0.9, 0.8], [])

    with pytest.raises(bridge.DetectorContractError, match="lengths"):
        bridge.detect_image_bytes(
            _png(),
            kind="face",
            model_path=model_path,
            yolo_factory=lambda _path: model,
        )


def test_cli_writes_only_bounded_json_to_stdout_and_errors_to_stderr(
    bridge: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "face_yolov8m.pt"
    model_path.write_bytes(b"synthetic-model")
    stdin = SimpleNamespace(buffer=io.BytesIO(b"synthetic-image"))
    stdout_buffer = io.BytesIO()
    stderr_buffer = io.StringIO()
    stdout = SimpleNamespace(buffer=stdout_buffer)
    monkeypatch.setattr(bridge.sys, "stdin", stdin)
    monkeypatch.setattr(bridge.sys, "stdout", stdout)
    monkeypatch.setattr(bridge.sys, "stderr", stderr_buffer)
    monkeypatch.setattr(
        bridge,
        "detect_image_bytes",
        lambda data, **kwargs: {
            "schema": bridge.DETECTOR_SCHEMA,
            "kind": kwargs["kind"],
            "width": 64,
            "height": 48,
            "detections": [],
            "input_size": len(data),
        },
    )

    assert bridge.main(["--kind", "face", "--model", str(model_path), "--device", "cpu"]) == 0
    assert json.loads(stdout_buffer.getvalue()) == {
        "schema": bridge.DETECTOR_SCHEMA,
        "kind": "face",
        "width": 64,
        "height": 48,
        "detections": [],
        "input_size": len(b"synthetic-image"),
    }
    assert stderr_buffer.getvalue() == ""
