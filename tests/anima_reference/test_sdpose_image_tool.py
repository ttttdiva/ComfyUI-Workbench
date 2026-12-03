import io
from types import SimpleNamespace

import pytest
from generation_studio.comfy import ComfyAdapterError
from generation_studio.sdpose_image_tool import extract_sdpose_image
from PIL import Image

from tests.anima_reference.test_role_ref_kv import role_caps


def png(color):
    buffer = io.BytesIO()
    Image.new("RGB", (40, 56), color).save(buffer, format="PNG")
    return buffer.getvalue()


class PreviewAdapter:
    async def capabilities(self):
        return role_caps()

    async def stage_image_input(self, name, content, mime):
        assert mime == "image/png"
        assert Image.open(io.BytesIO(content)).size == (40, 56)
        return name

    async def submit_utility(self, graph, *, client_id):
        assert client_id == "prn_sdpose_preview_test"
        self.save_node_id = next(
            key for key, node in graph.items() if node["class_type"] == "SaveImage"
        )
        pose_node = graph[self.save_node_id]["inputs"]["images"][0]
        assert graph[pose_node]["class_type"] == "SDPoseDrawKeypoints"
        return SimpleNamespace(prompt_id="sdpose-preview-test")

    async def progress(self, prompt_id):
        return SimpleNamespace(state="completed")

    async def history(self, prompt_id):
        return {
            "outputs": {
                self.save_node_id: {"images": [{"filename": "skeleton.png", "type": "output"}]}
            }
        }

    async def fetch_output(self, reference):
        assert reference.node_id == self.save_node_id
        return self.result_png

    async def cancel(self, prompt_id):
        raise AssertionError("A completed utility must remain completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("color", ["red", "black"])
async def test_extract_sdpose_returns_only_the_detected_skeleton(color):
    adapter = PreviewAdapter()
    adapter.result_png = png(color)

    async def check_active():
        pass

    if color == "black":
        with pytest.raises(ComfyAdapterError, match="骨格を検出できません"):
            await extract_sdpose_image(
                adapter, png("blue"), check_active, "prn_sdpose_preview_test"
            )
    else:
        result = await extract_sdpose_image(
            adapter, png("blue"), check_active, "prn_sdpose_preview_test"
        )
        assert result.content == adapter.result_png
        assert (result.width, result.height, result.mime_type) == (40, 56, "image/png")
