from packages.generation_studio.material_prompt_expansion import expand_material_mentions


def binding(handle, suffix):
    return {
        "handle": handle,
        "component_id": f"vpc_{suffix}",
        "component_revision_id": f"vpcr_{suffix}",
        "checksum": suffix * 64,
    }


def test_素材を展開し重複を除き未登録の絵師を残す():
    result = expand_material_mentions(
        "@ミナ と @ＭＩＮＡ と @artist",
        [binding("ミナ", "a"), binding("mina", "b")],
        [
            {"template_source": "blue hair, maid", "negative_template_source": "blur, watermark"},
            {"natural_text": "a dancer", "negative_template_source": "watermark, low quality"},
        ],
    )
    assert result.prompt == "blue hair, maid と a dancer と @artist"
    assert result.negative == "blur, watermark, low quality"
    assert [receipt["field"] for receipt in result.receipts] == ["template_source", "natural_text"]
    assert result.receipts[0]["revision_id"] == "vpcr_a"


def test_同一handleは一度だけ展開し未使用素材のnegativeを追加しない():
    result = expand_material_mentions(
        "@Mina, @ｍｉｎａ, @artist",
        [binding("mina", "a"), binding("unused", "b")],
        [
            {"positive_segments": [{"template_source": "red hair"}, {"template_source": "maid"}], "negative_template_source": "blur"},
            {"template_source": "unused", "negative_template_source": "unused negative"},
        ],
    )
    assert result.prompt == "red hair, maid, , @artist"
    assert result.negative == "blur"
    assert len(result.receipts) == 1
    assert result.receipts[0]["field"] == "positive_segments"


def test_tag展開は英語の本文と読点で区切り日本語の助詞には付けない():
    tags = {"template_source": "blue hair, maid"}
    assert expand_material_mentions("@ミナ walks slowly", [binding("ミナ", "a")], [tags]).prompt == "blue hair, maid, walks slowly"
    assert expand_material_mentions("night, @ミナ", [binding("ミナ", "a")], [tags]).prompt == "night, blue hair, maid"
    assert expand_material_mentions("walks with @ミナ", [binding("ミナ", "a")], [tags]).prompt == "walks with, blue hair, maid"
    assert expand_material_mentions("@ミナ と歩く", [binding("ミナ", "a")], [tags]).prompt == "blue hair, maid と歩く"
    natural = {"natural_text": "a dancer"}
    assert expand_material_mentions("@ミナ walks", [binding("ミナ", "a")], [natural]).prompt == "a dancer walks"
