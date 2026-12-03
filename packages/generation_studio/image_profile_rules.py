"""Pure checkpoint classification and tuning rules shared by image clients.

The legacy mobile bridge used to own the SDXL/Illustrious checkpoint naming
rules.  This module is deliberately a dependency-free semantic helper so the
Standalone catalog can reuse the same behaviour without importing the bridge.
It does not inspect ComfyUI, read files, or expose a path to a caller.

The bridge's compatibility adapter still owns the legacy ``sdxl:<checkpoint>``
identifier and all of its other profile families.  Functions here operate on
the server-owned checkpoint enum value and return ordinary data that callers
can adapt to their own API contract.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

SDXL_FAMILY = "sdxl"


def checkpoint_basename(checkpoint: str) -> str:
    """Return the safe display basename used by the legacy bridge.

    Comfy enum values are normally relative names and may contain folders.
    ``PurePath`` is intentionally used only for display/rule matching; this
    helper never resolves a filesystem path.
    """

    return PurePath(str(checkpoint or "")).name


def checkpoint_label(checkpoint: str) -> str:
    """Return the default human-facing label without the file extension."""

    return checkpoint_basename(checkpoint).rsplit(".", 1)[0]


def checkpoint_tuning(
    config: Mapping[str, Any] | None,
    checkpoint: str,
) -> tuple[dict[str, Any], str, str]:
    """Resolve one checkpoint's deterministic defaults and display metadata.

    Name rules are applied in declaration order and exact basename overrides
    are applied last, matching the mobile bridge contract.  The return value
    is ``(defaults_patch, label, source_note)``.  Both rule collections are
    treated as untrusted config data and malformed entries are ignored rather
    than becoming a source of provider/path input.
    """

    cfg = config if isinstance(config, Mapping) else {}
    name = checkpoint_basename(checkpoint)
    lowered = name.lower()
    patch: dict[str, Any] = {}
    label = ""
    suffix = ""
    source = ""

    rules = cfg.get("checkpoint_rules")
    if isinstance(rules, Sequence) and not isinstance(rules, (str, bytes, bytearray)):
        for raw_rule in rules:
            if not isinstance(raw_rule, Mapping):
                continue
            match = str(raw_rule.get("match") or "").lower()
            if match and match in lowered:
                defaults = raw_rule.get("defaults")
                if isinstance(defaults, Mapping):
                    patch.update(dict(defaults))
                rule_suffix = str(raw_rule.get("label_suffix") or "")
                if rule_suffix:
                    suffix = rule_suffix

    overrides = cfg.get("checkpoint_overrides")
    override = overrides.get(name) if isinstance(overrides, Mapping) else None
    if isinstance(override, Mapping):
        defaults = override.get("defaults")
        if isinstance(defaults, Mapping):
            patch.update(dict(defaults))
        label = str(override.get("label") or "")
        source = str(override.get("source") or "")

    if not label:
        label = f"{checkpoint_label(name)}{' · ' + suffix if suffix else ' · SDXL'}"
    return patch, label, source


def classify_checkpoint_family(
    checkpoint: str,
    *,
    claimed_checkpoints: Sequence[str] = (),
    excluded_checkpoints: Sequence[str] = (),
) -> str | None:
    """Classify a live checkpoint for generic image-profile projection.

    The bridge historically treats every checkpoint not claimed by another
    configured family as an SDXL candidate.  Keeping that policy here makes
    the Standalone catalog and compatibility bridge agree while allowing
    explicit family claims/exclusions to prevent a duplicate profile.  A
    ``None`` result means the checkpoint is owned by another family or has no
    usable name.
    """

    name = str(checkpoint or "")
    if not name.strip():
        return None
    claimed = {
        str(item)
        for values in (claimed_checkpoints or (), excluded_checkpoints or ())
        for item in values
    }
    if name in claimed:
        return None
    return SDXL_FAMILY


def sdxl_checkpoint_defaults(
    config: Mapping[str, Any] | None,
    checkpoint: str,
    *,
    family_defaults: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Merge family defaults with the shared per-checkpoint tuning patch."""

    patch, label, source = checkpoint_tuning(config, checkpoint)
    defaults = {**dict(family_defaults or {}), **patch}
    defaults["checkpoint"] = checkpoint
    return defaults, label, source


__all__ = [
    "SDXL_FAMILY",
    "checkpoint_basename",
    "checkpoint_label",
    "checkpoint_tuning",
    "classify_checkpoint_family",
    "lavender_author_recommendation_metadata",
    "sdxl_checkpoint_defaults",
]


# 明示登録した名前だけをAnimaへ分類する。filenameから構造/作者推奨を推定しない。
ANIMA_LAVENDER_WORKFLOW = "builtin_anima_lavender"
ANIMA_LAVENDER_EXTRA_NODES = ("CFGZeroStar",)
ANIMA_LAVENDER_NODE_INPUTS = {
    "CFGZeroStar": frozenset({"model"}),
}
# 既に保存されたv1 Runのgraphを再実行するときだけ使う旧契約。
ANIMA_LAVENDER_V1_EXTRA_NODES = ("CFGZeroStar", "DanbooruCaptionJSON")
ANIMA_LAVENDER_V1_NODE_INPUTS = {
    **ANIMA_LAVENDER_NODE_INPUTS,
    "DanbooruCaptionJSON": frozenset({
        "year", "preference_level", "artist", "copyright", "character",
        "image_description", "extra_tags",
    }),
}


@dataclass(frozen=True)
class AnimaModelProfile:
    filename: str
    family_key: str
    family_label: str
    label: str
    defaults: Mapping[str, Any]
    workflow: str = "builtin_anima"
    reference_supported: bool = False
    kawai_inpaint_supported: bool = False
    source_url: str | None = None
    publisher_sha256: str | None = None
    local_sha256: str | None = None
    compatibility_verified: bool = False
    lora_supported: bool = True


_ANIMA_APP_DEFAULTS = {
    "width": 1536, "height": 1280, "steps": 30, "cfg": 4.0,
    "sampler_name": "er_sde", "scheduler": "simple",
}
_LAVENDER_DEFAULTS = {
    "width": 1280, "height": 1280, "steps": 25, "cfg": 4.0,
    "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0,
    "negative_prompt": "", "seed": 0,
}
_LAVENDER_SOURCE = "https://huggingface.co/Johnny-Z/Anima-Light-Lavender"
_LAVENDER_AUTHOR_README = (
    "https://huggingface.co/Johnny-Z/Anima-Light-Lavender/"
    "blob/28bffb64500395361020adc25d056a55ed1f48cc/README.md"
)
_LAVENDER_AUTHOR_REVISION = "28bffb64500395361020adc25d056a55ed1f48cc"
_LAVENDER_AUTHOR_FILENAMES = frozenset({
    "anima-light-lavender.safetensors",
    "anima-light-lavender_mxfp8.safetensors",
})
_LAVENDER_AUTHOR_SELECTION_IDS = {
    "anima-light-lavender.safetensors": "ims_8fd6a065bede5adead3bbea0759ec6b3",
    "anima-light-lavender_mxfp8.safetensors": "ims_ae0879fafae5bf0c3b5c819811e46baa",
}
_LAVENDER_AUTHOR_SETTINGS = {
    "sampler_name": "euler",
    "scheduler": "simple",
    "steps": 25,
    "cfg": 4.0,
}
_CAT_TOWER_PLUS_SOURCE = "https://civitai.red/models/2983186/anima-cat-tower-plus?modelVersionId=3381954"
# Nya Iris v3.0作者の説明に明記されたsampling範囲から、アプリの保存
# presetとして再現可能な1組を選ぶ。解像度はカードに固定記載がないため、
# 既存のAnima互換解像度を維持し、作者推奨とは表示しない。
_NYA_IRIS_NEGATIVE = (
    "score_1, score_2, score_3, worst quality, low quality, blurry, lowres, "
    "extra fingers, bad feets, bad eyes, logo, noisy, watermark, signature"
)
_NYA_IRIS_DEFAULTS = {
    "width": 1536, "height": 1280, "steps": 30, "cfg": 5.5,
    "sampler_name": "dpmpp_2m_sde_gpu", "scheduler": "sgm_uniform",
    "denoise": 1.0, "negative_prompt": _NYA_IRIS_NEGATIVE, "seed": 0,
}
_PPP_ANIMA_DEFAULTS = {
    # 作者推奨は約25-30 steps。残りはWorkbench presetに採用した公開例。
    "width": 1024, "height": 1472, "steps": 30, "cfg": 5.0,
    "sampler_name": "euler", "scheduler": "normal",
    "denoise": 1.0, "negative_prompt": "", "seed": 0,
}
# Plus作者にsampling値の記載はない。base Anima-2.9Bの範囲から選んだ
# アプリ既定値であり、Plus作者の推奨値・実測済み品質とは区別する。
_CAT_TOWER_PLUS_DEFAULTS = {
    "width": 1152, "height": 1536, "steps": 30, "cfg": 4.0,
    "sampler_name": "euler", "scheduler": "sgm_uniform", "denoise": 1.0,
    "negative_prompt": "worst quality, low quality, blurry, jpeg artifacts, lowres",
    "seed": 0,
}
# v1.1の固定sampling推奨は未確認。既存Animaのアプリ値と作者本文の
# negativeを分けて採用し、v0.1/Body Repairのidentityへaliasしない。
_CAT_TOWER_V11_DEFAULTS = {
    **_ANIMA_APP_DEFAULTS,
    "denoise": 1.0,
    "negative_prompt": "worst quality, low quality, blurry, jpeg artifacts, lowres",
    "seed": 0,
}
# Turbo base由来の試験設定。v5作者固有の推奨値とは区別する。
_ONE_OBSESSION_V5_DEFAULTS = {
    "width": 1024, "height": 1024, "steps": 10, "cfg": 1.0,
    "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0,
    "negative_prompt": "", "seed": 0,
}
ANIMA_ONE_OBSESSION_V5_CANDIDATE = AnimaModelProfile(
    "oneObsessionAnima_v50.safetensors", "anima-one-obsession-v5", "Anima / One obsession",
    "One obsession Anima v5.0 · Turbo base-derived settings", _ONE_OBSESSION_V5_DEFAULTS,
    source_url="https://civitai.com/models/2695493?modelVersionId=3443487",
    publisher_sha256="fa070a7893839cd7e110a9bff6d9e3b856c4f7ae01d8d2d77f8b91c61a957261",
    lora_supported=False,
)
ANIMA_MODEL_PROFILES = (
    AnimaModelProfile(
        "animaCatTower_v01.safetensors", "anima-cat-tower", "Anima / Cat Tower",
        "Anima Cat Tower v0.1", _ANIMA_APP_DEFAULTS, reference_supported=True,
        source_url="https://civitai.com/models/2383017/anima-cat-tower?modelVersionId=2679749",
        publisher_sha256="f6dd341c93f1283885d7e4e529b1175a8e58f267e86326ab6f1e5851d4ed65df",
    ),
    AnimaModelProfile(
        "anima-light-lavender.safetensors", "anima-light-lavender", "Anima / Lavender",
        "Anima Light Lavender BF16 · official workflow", _LAVENDER_DEFAULTS,
        workflow=ANIMA_LAVENDER_WORKFLOW, source_url=_LAVENDER_SOURCE,
        publisher_sha256="2bc7a1d7d3e2a5484d06d720a0845e72d346e664ae6b6d3ccce9e74f95331a55",
    ),
    AnimaModelProfile(
        "anima-light-lavender_mxfp8.safetensors", "anima-light-lavender", "Anima / Lavender",
        "Anima Light Lavender MXFP8 · official workflow", _LAVENDER_DEFAULTS,
        workflow=ANIMA_LAVENDER_WORKFLOW, source_url=_LAVENDER_SOURCE,
        publisher_sha256="ce743ff0fac155ab9872134bcb4aab8686e74cd756748ecf0a46f59f0b08d3a7",
    ),
    AnimaModelProfile(
        "nyaIrisAnima_29BV30.safetensors", "anima-nya-iris", "Anima / Nya Iris",
        "Nya Iris Anima v3.0 · author sampling / app resolution", _NYA_IRIS_DEFAULTS,
        source_url="https://civitai.com/models/2627159/nya-iris-anima?modelVersionId=3313377",
        publisher_sha256="93fac132463e00eca6c5308478a4654b173a4299ee2f5cc7da2223ed061b09ae",
        local_sha256="93fac132463e00eca6c5308478a4654b173a4299ee2f5cc7da2223ed061b09ae",
    ),
    AnimaModelProfile(
        "anima_cat_tower_plus_v0.1.safetensors", "anima-cat-tower-plus", "Anima / Cat Tower Plus",
        "Anima Cat Tower Plus v0.1 BF16 · base-derived app defaults", _CAT_TOWER_PLUS_DEFAULTS,
        source_url=_CAT_TOWER_PLUS_SOURCE,
        publisher_sha256="c08091725a546ceafac3638d5626541a8a3ddca17b3c0adf11a74604199d9ffa",
        # 28層Anima LoRAは40層base用remapが必要。汎用stackへ暗黙に通さない。
        lora_supported=False,
    ),
    AnimaModelProfile(
        "anima_cat_tower_plus_v0.1_int8-convrot.safetensors", "anima-cat-tower-plus", "Anima / Cat Tower Plus",
        "Anima Cat Tower Plus v0.1 INT8 · compatibility candidate", _CAT_TOWER_PLUS_DEFAULTS,
        source_url=_CAT_TOWER_PLUS_SOURCE,
        publisher_sha256="51ca3e7ff9dcbc8ebaebad15d4210534f80aafc15fffc7e0dcc7d0e1ae63e52d",
        lora_supported=False,
    ),
    AnimaModelProfile(
        "pppAnima38BQwen06B_v20.safetensors", "anima-ppp", "Anima / PPP",
        "PPP Anima 3.8B / Qwen 0.6B v2.0 · public example preset", _PPP_ANIMA_DEFAULTS,
        # 2026-10-09: 固定画像の実GPU旧新比較で通常参照・属性変更を確認。
        # 28層patchの部分作用であり、全層・LoRA・部分修復品質の全面認定ではない。
        kawai_inpaint_supported=True,
        source_url="https://civitai.com/models/2947547/ppp-anima-38b-qwen-06b?modelVersionId=3359866",
        publisher_sha256="3168385ae92a6b08126635d6afa9a78b8f97f6260a795e737659c1a9c49d90a1",
        lora_supported=False,
    ),
    AnimaModelProfile(
        "animaCatTower_v11.safetensors", "anima-cat-tower-v11", "Anima / Cat Tower v1.1",
        "Anima Cat Tower v1.1 · app sampling / author negative", _CAT_TOWER_V11_DEFAULTS,
        source_url="https://civitai.com/models/2383017/anima-cat-tower?modelVersionId=3368209",
        publisher_sha256="2d0343cd690a5c5c8539e23d70576e035dd5bf508b3791a641dd07675e72b124",
        # 通常生成だけを受入対象とし、未検証LoRA/referenceは広告しない。
        lora_supported=False,
    ),
    AnimaModelProfile(
        "anima-base-v1.0.safetensors", "anima-base-v1", "Anima / Base v1.0",
        "Anima Base v1.0 · Kawai Inpaint", _ANIMA_APP_DEFAULTS,
        kawai_inpaint_supported=True,
        source_url="https://huggingface.co/circlestone-labs/Anima/blob/457fbf842cb86e96af72c65bdd13e3f1c448de84/split_files/diffusion_models/anima-base-v1.0.safetensors",
        publisher_sha256="bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
        local_sha256="bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e",
    ),
    AnimaModelProfile(
        "anima-turbo-v1.2.safetensors", "anima-turbo-v12", "Anima / Turbo v1.2",
        "Anima Turbo v1.2", {
            **_ANIMA_APP_DEFAULTS,
            "steps": 10, "cfg": 1.0, "sampler_name": "euler",
            "denoise": 1.0, "negative_prompt": "", "seed": 0,
        },
        source_url="https://huggingface.co/circlestone-labs/Anima/blob/main/split_files/diffusion_models/anima-turbo-v1.2.safetensors",
        publisher_sha256="61399914175858db09b03f329a93193277a8e682077695b5ee006c12fb22be21",
    ),
    ANIMA_ONE_OBSESSION_V5_CANDIDATE,
)


def lavender_author_recommendation_metadata(
    checkpoint: str,
    *,
    selection_id: str,
) -> dict[str, Any] | None:
    """Return only the explicit Lavender author settings for known files.

    Profile defaults are deliberately kept separate: they include app-level
    compatibility values and must not become author recommendations by
    accident.  The weight publisher SHA remains provenance on the profile;
    this projection carries only the public model-card pin and generation
    settings accepted by the recommendation contract.
    """

    basename = str(checkpoint or "").replace("\\", "/").rsplit("/", 1)[-1]
    if (
        basename not in _LAVENDER_AUTHOR_FILENAMES
        or _LAVENDER_AUTHOR_SELECTION_IDS.get(basename) != selection_id
    ):
        return None
    return {
        "source_ref": _LAVENDER_AUTHOR_README,
        "revision": _LAVENDER_AUTHOR_REVISION,
        "settings": dict(_LAVENDER_AUTHOR_SETTINGS),
    }


def anima_relative_name(value: str) -> str | None:
    """安全なlive enumの照合専用。実行には元のenumをそのまま保持する。"""
    name = str(value or "").replace("\\", "/")
    if not name or ":" in name or any(ord(c) < 32 for c in name):
        return None
    if any(part in {"", ".", ".."} for part in name.split("/")):
        return None
    return name


def anima_profile_for_checkpoint(value: str) -> AnimaModelProfile | None:
    name = anima_relative_name(value)
    if name is None:
        return None
    basename = name.rsplit("/", 1)[-1]
    return next((profile for profile in ANIMA_MODEL_PROFILES if profile.filename == basename), None)


def anima_inventory_matches(profile: AnimaModelProfile, values: Sequence[str]) -> tuple[str, ...]:
    """完全basename一致のみ。曖昧な複数配置は呼び出し側でfail-closedにする。"""
    return tuple(dict.fromkeys(value for value in values if anima_profile_for_checkpoint(value) == profile))
