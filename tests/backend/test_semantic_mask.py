import io

import numpy as np
import pytest
from generation_studio.semantic_mask import detection_graph, edit_mask
from PIL import Image, ImageDraw


@pytest.mark.asyncio
async def test_utility_uses_existing_principal_contract_and_safe_history_output():
    from types import SimpleNamespace

    from generation_studio.semantic_mask import detect_semantic_mask
    calls = []
    mask = Image.new("L", (100, 100))
    ImageDraw.Draw(mask).rectangle((32, 21, 43, 27), fill=255)
    class Adapter:
        async def stage_image_input(self, name, source, mime): return name
        async def submit_utility(self, graph, *, client_id):
            assert client_id.startswith("prn_")
            calls.append(client_id)
            return SimpleNamespace(prompt_id="12345678-abcd-1234-abcd-123456789012")
        async def progress(self, prompt_id): return SimpleNamespace(state="completed")
        async def history(self, prompt_id): return {"outputs": {"6": {"images": [{"filename": "mask.png", "subfolder": "codex_validation", "type": "output"}]}}}
        async def fetch_output(self, ref): return png(mask)
        async def cancel(self, prompt_id): raise AssertionError("completed utility must remain completed")
    async def active(): pass
    result = await detect_semantic_mask(Adapter(), png(Image.new("RGB", (100, 100))), "eyes", active, "prn_synthetic_recognition")
    assert calls == ["prn_synthetic_recognition"]
    assert result.width == result.height == 100


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("box", [(12, 20, 22, 30), (60, 70, 80, 82)])
def test_mask_follows_detected_object_not_fixed_image_coordinates(box):
    source = png(Image.new("RGB", (100, 100), "blue"))
    mask = Image.new("L", (100, 100))
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    result = edit_mask(source, [png(mask)])
    detected = Image.open(io.BytesIO(result.content))
    assert detected.getpixel((box[0], box[1])) == 255
    assert detected.getpixel((0, 0)) == 0
    assert detected.getpixel((99, 99)) == 0
    assert result.width == result.height == 100


def test_no_detection_or_wrong_source_dimensions_fails_closed():
    source = png(Image.new("RGB", (100, 100)))
    with pytest.raises(ValueError, match="認識できません"):
        edit_mask(source, [png(Image.new("L", (100, 100)))])
    with pytest.raises(ValueError, match="寸法"):
        edit_mask(source, [png(Image.new("L", (90, 100), 255))])


def test_graph_uses_existing_text_detector_and_all_target_instances():
    graph = detection_graph("scoped.png", "red car")
    assert graph["3"]["inputs"]["text"] == "red car:8"
    assert graph["4"]["inputs"]["individual_masks"] is True
    assert "bboxes" not in graph["4"]["inputs"]


def test_soft_boundary_keeps_detected_core_and_exact_zero_outside_support():
    source = png(Image.new("RGB", (200, 160), "blue"))
    detected = Image.new("L", (200, 160))
    ImageDraw.Draw(detected).rectangle((60, 60, 120, 80), fill=255)
    result = np.array(Image.open(io.BytesIO(edit_mask(source, [png(detected)]).content)))
    assert np.all(result[60:81, 60:121] == 255)
    assert np.any((result > 0) & (result < 255))
    assert np.all(result[:47] == 0) and np.all(result[94:] == 0)
    # 同じ元画像/候補を合成しても範囲外は全channel完全一致する。
    original = Image.new("RGB", (200, 160), "blue")
    edited = Image.composite(Image.new("RGB", original.size, "red"), original, Image.fromarray(result))
    assert np.array_equal(np.array(edited)[result == 0], np.array(original)[result == 0])
    row = np.array(edited)[:, 90, 0].astype(int)
    assert np.abs(np.diff(row)).max() < 100  # 0→255の矩形継ぎ目を作らない。


def test_feather_does_not_hide_an_excessive_selected_area():
    with pytest.raises(ValueError, match="画像の大部分"):
        edit_mask(png(Image.new("RGB", (100, 100))), [png(Image.new("L", (100, 100), 255))])
