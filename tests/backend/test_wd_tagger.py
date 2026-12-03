import csv
import io
import json
from pathlib import Path

import numpy as np
import pytest
from generation_studio.reference_tagging import ReferenceTaggerError
from generation_studio.wd_tagger import WD_COUNT, WdCanaryService, load_wd_labels, preprocess_wd
from PIL import Image


def test_wd_preprocess_white_padding_and_bgr():
    image = Image.new("RGB", (8, 4), (255, 0, 0))
    data = io.BytesIO()
    image.save(data, format="PNG")
    result = preprocess_wd(data.getvalue())
    assert result.shape == (3, 448, 448)
    np.testing.assert_allclose(result[:, 224, 224], [-1, -1, 1])
    np.testing.assert_allclose(result[:, 0, 0], [1, 1, 1])
    assert np.isfinite(result).all()


def test_wd_thin_image_rejected_before_canvas_allocation(monkeypatch):
    import generation_studio.wd_tagger as wd

    data = io.BytesIO()
    Image.new("RGB", (9, 1), "red").save(data, format="PNG")
    monkeypatch.setattr(wd, "MAX_IMAGE_PIXELS", 64)
    monkeypatch.setattr(wd.Image, "new", lambda *args, **kwargs: pytest.fail("canvas allocated"))
    with pytest.raises(ReferenceTaggerError, match="dimensions"):
        preprocess_wd(data.getvalue())


def test_wd_square_limit_boundary(monkeypatch):
    import generation_studio.wd_tagger as wd

    data = io.BytesIO()
    Image.new("RGB", (8, 1), "red").save(data, format="PNG")
    monkeypatch.setattr(wd, "MAX_IMAGE_PIXELS", 64)
    assert preprocess_wd(data.getvalue()).shape == (3, 448, 448)


def test_wd_manifest_default_and_override(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_WD_TAGGER_MANIFEST", raising=False)
    expected = tmp_path / "runtime" / "generation-studio" / "wd-reference-image-tagger.json"
    assert WdCanaryService(tmp_path).manifest_path == expected
    monkeypatch.setenv("GENERATION_STUDIO_WD_TAGGER_MANIFEST", str(tmp_path / "shared.json"))
    assert WdCanaryService(tmp_path).manifest_path == tmp_path / "shared.json"
    assert (
        WdCanaryService(tmp_path, manifest_path=tmp_path / "explicit.json").manifest_path
        == tmp_path / "explicit.json"
    )


def test_missing_bundle_is_not_available(tmp_path: Path):
    service = WdCanaryService(tmp_path, manifest_path=tmp_path / "missing.json")
    assert not service.capabilities()["available"]
    with pytest.raises(ReferenceTaggerError, match="bundle unavailable"):
        service._load_wd()


def test_labels_require_exact_count_and_categories(tmp_path: Path):
    path = tmp_path / "tags.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["name", "category"])
        writer.writerows((f"tag_{index}", "4" if index == 0 else "0") for index in range(WD_COUNT))
    tags = load_wd_labels(path)
    assert len(tags) == WD_COUNT and tags[0].group == "character"
    path.write_text("name,category\na,0\n", encoding="utf-8")
    with pytest.raises(ReferenceTaggerError):
        load_wd_labels(path)


def test_wd_rejects_wrong_shape_and_reuses_loaded_model(tmp_path: Path, monkeypatch):
    service = WdCanaryService(tmp_path, runtime_loader=lambda _: lambda x: np.zeros((1, 2)))
    monkeypatch.setattr(service, "_load_wd", lambda: (lambda x: np.zeros((1, 2)), (), "a" * 40))
    data = io.BytesIO()
    Image.new("RGB", (2, 2)).save(data, format="PNG")
    with pytest.raises(ReferenceTaggerError, match="invalid scores"):
        service.analyze_image_bytes(data.getvalue())


import hashlib


def test_wd_manifest_hash_and_repeated_use(tmp_path: Path, monkeypatch):
    import generation_studio.wd_tagger as wd

    monkeypatch.setattr(wd, "WD_COUNT", 2)
    config = {
        "architecture": "eva02_large_patch14_448",
        "num_classes": 2,
        "model_args": {"img_size": 448, "ref_feat_shape": [32, 32]},
        "global_pool": "avg",
        "pretrained_cfg": {
            "input_size": [3, 448, 448],
            "interpolation": "bicubic",
            "crop_pct": 1.0,
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
        },
    }
    contents = {
        "config.json": json.dumps(config),
        "export.json": json.dumps({"tag_outputs": 2, "artist_outputs": 0}),
        "selected_tags.csv": "name,category\nred,0\nblue,4\n",
        "model.safetensors": "fixture",
    }
    files = {}
    for name, content in contents.items():
        data = content.encode()
        (tmp_path / name).write_bytes(data)
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    monkeypatch.setattr(wd, "WD_HASHES", {name: item["sha256"] for name, item in files.items()})
    monkeypatch.setattr(wd, "WD_REVISION", "a" * 40)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "repository": wd.WD_REPOSITORY,
                "revision": "a" * 40,
                "bundlePath": str(tmp_path),
                "files": files,
            }
        ),
        encoding="utf-8",
    )
    loads = []

    def loader(_):
        loads.append(1)
        return lambda pixels: np.array([[0.0, 1.0]], dtype=np.float32)

    service = WdCanaryService(tmp_path, manifest_path=manifest, runtime_loader=loader)
    image = io.BytesIO()
    Image.new("RGB", (2, 2)).save(image, format="PNG")
    first = service.analyze_image_bytes(image.getvalue(), threshold=0.55)
    second = service.analyze_image_bytes(image.getvalue(), threshold=0.55)
    assert first == second and len(loads) == 1 and first["tags"][0]["tag"] == "blue"
    original = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**original, "revision": "b" * 40}), encoding="utf-8")
    assert not WdCanaryService(
        tmp_path, manifest_path=manifest, runtime_loader=loader
    ).capabilities()["installed"]
    manifest.write_text(json.dumps(original), encoding="utf-8")
    (tmp_path / "model.safetensors").write_text("broken!", encoding="utf-8")
    fresh = WdCanaryService(tmp_path, manifest_path=manifest, runtime_loader=loader)
    with pytest.raises(ReferenceTaggerError):
        fresh.analyze_image_bytes(image.getvalue())
