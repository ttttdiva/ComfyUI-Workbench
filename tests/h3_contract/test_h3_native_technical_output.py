import copy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "native_technical_output", Path(__file__).resolve().parents[2] / "scripts" / "video-native-fl2va-technical-run.py"
)
operator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator)


@pytest.fixture
def history():
    video = {"filename": "result.mp4", "subfolder": "codex_validation/test", "type": "output"}
    poster = {"filename": "poster.png", "subfolder": "codex_validation/test", "type": "output"}
    return {"outputs": {"14": {"gifs": [video], "images": [copy.deepcopy(video), poster,
        {**poster, "filename": "poster2.png"}]}}}


def test_final_output_deduplicates_video_and_ignores_posters(history):
    result = operator._certified_video_output("prompt-1", history, "14")
    assert (result.node_id, result.filename, result.subfolder, result.file_type) == (
        "14", "result.mp4", "codex_validation/test", "output")


@pytest.mark.parametrize("mutation", ["other_video", "traversal", "unsafe_folder", "wrong_type",
                                      "unsupported", "malformed", "foreign_node", "false_prefix"])
def test_final_output_rejects_ambiguous_unsafe_and_foreign_entries(history, mutation):
    node = history["outputs"]["14"]
    if mutation == "other_video":
        node["gifs"].append({**node["gifs"][0], "filename": "other.mp4"})
    elif mutation == "traversal":
        node["gifs"][0]["filename"] = "../result.mp4"
    elif mutation == "unsafe_folder":
        node["gifs"][0]["subfolder"] = "codex_validation/../outside"
    elif mutation == "wrong_type":
        node["gifs"][0]["type"] = "temp"
    elif mutation == "unsupported":
        node["gifs"][0]["filename"] = "result.gif"
    elif mutation == "malformed":
        node["gifs"].append(None)
    elif mutation == "foreign_node":
        history["outputs"]["15"] = history["outputs"].pop("14")
    else:
        node["gifs"][0]["subfolder"] = "codex_validation_other"
    with pytest.raises(ValueError):
        operator._certified_video_output("prompt-1", history, "14")
