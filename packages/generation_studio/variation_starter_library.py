"""標準Prompt素材。独自に記述した短い構図指示で、外部モデルのDLは不要。"""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_LIBRARY_DIR = Path(__file__).resolve().parent / "data" / "prompt_library"
_ROLE_METADATA = {"pose": "pose", "character": "character", "outfit": "outfit"}
_SKIP_LIBRARY_FILES = frozenset({"bundles.json", "catalog.json", "presets.json", "scene_sets.json"})
PROMPT_BUNDLE_SCHEMA_VERSION = 1

# slug | 表示名 | 生成へ渡す原文。既存素材の編集・archive状態は上書きしない。
POSES = {
    1: """
standing|立つ|standing, relaxed posture
contrapposto|片脚重心|standing, weight on one leg, contrapposto
arms-crossed|腕を組む|standing with arms crossed
hands-hips|腰に手|standing, hands on hips
hand-chest|胸に手|one hand resting on chest
hands-behind|手を後ろへ|standing with hands behind back
hands-together|両手を合わせる|hands clasped in front
hand-chin|顎に手|one hand under chin, thoughtful pose
hand-cheek|頬に手|hand resting against cheek
hand-hair|髪に触れる|one hand touching hair
wave|手を振る|waving with one hand
peace|ピース|raising one hand in a V sign
point|指を差す|pointing to the side with one hand
reach|手を伸ばす|reaching forward with one hand
stretch|伸び|standing, stretching arms overhead
arms-open|両腕を広げる|arms spread wide, open posture
thumbs-up|親指を立てる|giving a thumbs up
look-back|振り返る|looking back over shoulder
lean-wall|壁にもたれる|leaning against a wall
lean-forward|前かがみ|leaning forward slightly
sitting-chair|椅子に座る|sitting on a chair, relaxed posture
sitting-edge|縁に腰かける|sitting on the edge of a bench
sitting-crossed|脚を組んで座る|sitting with legs crossed
sitting-floor|床に座る|sitting on the floor
sitting-knees|膝を抱える|sitting with knees drawn toward chest
sitting-side|横座り|sitting with both legs folded to one side
sitting-desk|机に向かう|sitting at a desk, hands resting on the table
kneeling|ひざまずく|kneeling upright
crouching|しゃがむ|crouching, balanced posture
lying-back|仰向け|lying on back, relaxed posture
lying-side|横向きに寝る|lying on side, head resting on a pillow
walking|歩く|walking, natural stride
running|走る|running, dynamic stride
jumping|ジャンプ|jumping into the air
turning|振り向く動作|turning around, flowing movement
dancing|ダンス|dancing, expressive arm movement
step-stairs|階段を上る|stepping up a staircase
balance|片脚でバランス|balancing on one leg, arms out
read-book|本を読む|reading an open book
hold-cup|カップを持つ|holding a cup with both hands
write|書く|writing in a notebook
phone|電話する|holding a phone near one ear
camera|カメラを構える|holding a camera at eye level
umbrella|傘を持つ|holding an open umbrella
flowers|花束を持つ|holding a bouquet of flowers
bag|バッグを肩に|carrying a bag over one shoulder
window|窓の外を見る|standing by a window, looking outside
rest-head|腕に頭を乗せる|resting head on folded arms at a table
""",
    2: """
side-by-side|二人で並ぶ|two people standing side by side
face-to-face|向かい合う|two people facing each other
back-to-back|背中合わせ|two people standing back to back
walking|二人で歩く|two people walking together
sit-bench|ベンチに並んで座る|two people sitting side by side on a bench
conversation|会話|two people in conversation, natural gestures
handshake|握手|two people shaking hands
high-five|ハイタッチ|two people giving a high five
hold-hands|手をつなぐ|two people holding hands
hug|抱き合う|two people embracing
share-book|一緒に本を読む|two people looking at an open book together
photo|二人の記念写真|two people posing for a photograph, looking at viewer
""",
    3: """
line|三人で並ぶ|three people standing in a row
walk|三人で歩く|three people walking together
sit|三人で座る|three people sitting on a bench
conversation|三人の会話|three people talking in a small group
triangle|三角配置|three people arranged in a triangular composition
photo|三人の記念写真|three people posing for a group photograph
""",
}
MODIFIERS = {
    "character": """
short-dark-hair|短い黒髪|adult person, short dark hair
long-dark-hair|長い黒髪|adult person, long dark hair
short-blond-hair|短い金髪|adult person, short blond hair
long-blond-hair|長い金髪|adult person, long blond hair
brown-hair|茶髪|adult person, medium length brown hair
red-hair|赤髪|adult person, wavy red hair
silver-hair|銀髪|adult person, silver hair
glasses|眼鏡|adult person, short hair, glasses
""",
    "outfit": """
casual|カジュアル|casual shirt, trousers
knit|ニット|knit sweater, trousers
hoodie|パーカー|hoodie, jeans
jacket|ジャケット|jacket over a plain shirt
suit|スーツ|tailored suit
dress|ワンピース|simple long dress
coat|コート|long coat, scarf
sport|スポーツウェア|sports jacket, track pants
shirt-skirt|シャツとスカート|button-up shirt, long skirt
kimono|着物|kimono
fantasy|旅人|fantasy traveler outfit, cloak
workwear|作業着|work overalls
""",
    "expression": """
neutral|自然な表情|neutral expression
smile|微笑む|gentle smile
laugh|笑う|laughing joyfully
thoughtful|考え込む|thoughtful expression
surprised|驚く|surprised expression
confident|自信|confident expression
serious|真剣|serious expression
curious|好奇心|curious expression
sleepy|眠そう|sleepy expression
sad|悲しい|sad expression
""",
    "background": """
studio|スタジオ|plain studio background
white|白背景|plain white background
park|公園|green park, trees
forest|森|forest clearing
beach|海辺|sandy beach, ocean
street|街路|city street
cafe|カフェ|cozy cafe interior
room|部屋|sunlit room
library|図書館|library interior, bookshelves
garden|庭|flower garden
mountains|山|mountain landscape
night-city|夜の街|city at night, distant lights
""",
    "camera": """
portrait|顔のアップ|close-up portrait
bust|バストアップ|bust shot
waist|腰から上|waist-up shot
full|全身|full body shot
wide|引き|wide shot
low|ローアングル|low camera angle
high|ハイアングル|high camera angle
profile|横顔|side profile view
""",
    "lighting": """
soft|柔らかい光|soft diffuse lighting
daylight|自然光|natural daylight
golden|夕方の光|warm golden hour lighting
backlight|逆光|backlighting, rim light
overcast|曇天|soft overcast lighting
studio|スタジオ照明|balanced studio lighting
moon|月明かり|cool moonlight
window|窓明かり|soft window light
""",
    "situation": """
quiet|静かな時間|quiet everyday moment
journey|旅の途中|a moment during a journey
rest|休憩|taking a short break
celebrate|お祝い|celebratory atmosphere
""",
    "composition": """
center|中央配置|centered composition
thirds|三分割|rule of thirds composition
symmetry|対称|symmetrical composition
space|余白|composition with generous negative space
""",
}


def _legacy_components() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []

    def add(role: str, rows: str, party_size: int | None = None) -> None:
        for row in rows.strip().splitlines():
            slug, label, prompt = row.split("|", 2)
            metadata: dict[str, Any] = {"kind": _ROLE_METADATA.get(role, "generic")}
            if party_size is not None:
                metadata["party_size"] = party_size
            result.append({
                "component_kind": "selectable",
                "role_id": role,
                "namespace_path": f"builtin/{role}/" + (f"{party_size}-person/" if party_size else "") + slug,
                "label": label,
                "template_source": prompt,
                "default_category": "positive",
                "metadata": metadata,
            })

    for count, rows in POSES.items():
        add("pose", rows, count)
    for role, rows in MODIFIERS.items():
        add(role, rows)
    return result


def _item_namespace(role: str | None, item: Mapping[str, Any], *, fragment: bool) -> str:
    if item.get("namespace"):
        return str(item["namespace"]).strip().casefold()
    category = str(item.get("category") or "general").strip().casefold()
    slug = str(item.get("slug") or "").strip().casefold()
    if not slug:
        raise ValueError("library item is missing slug/namespace")
    party_size = item.get("party_size")
    if fragment:
        return f"builtin/snippet/{category}/{slug}"
    if not role:
        raise ValueError(f"library item {slug} is missing role")
    if role == "pose" and party_size:
        return f"builtin/pose/{int(party_size)}-person/{category}/{slug}"
    return f"builtin/{role}/{category}/{slug}"


def _component_from_item(item: Mapping[str, Any], *, role: str | None, fragment: bool) -> dict[str, Any]:
    party_size = item.get("party_size")
    mode = str(item.get("mode") or "literal").strip().casefold()
    if mode not in {"literal", "one-of-lines"}:
        mode = "literal"
    if fragment:
        metadata: dict[str, Any] = {"kind": "generic", "mode": mode}
    elif role == "pose":
        metadata = {"kind": "pose", "party_size": int(party_size or 1), "mode": mode}
    elif role in _ROLE_METADATA:
        metadata = {"kind": _ROLE_METADATA[role], "mode": mode}
    else:
        metadata = {"kind": "generic", "mode": mode}
    provides = [str(label).strip().casefold() for label in item.get("provides") or () if str(label).strip()]
    label = str(item.get("label") or item.get("name") or "").strip()
    if not label:
        raise ValueError("library item is missing label")
    payload: dict[str, Any] = {
        "component_kind": "fragment" if fragment else "selectable",
        "namespace_path": _item_namespace(role, item, fragment=fragment),
        "label": label,
        "template_source": str(item.get("prompt") or item.get("template_source") or "").strip(),
        "default_category": "positive",
        "metadata": metadata,
    }
    if not fragment:
        payload["role_id"] = role
    negative = str(item.get("negative") or item.get("negative_prompt") or item.get("negative_template_source") or "").strip()
    if negative:
        payload["negative_template_source"] = negative
    if provides:
        payload["compatibility"] = {"provides": provides}
    if item.get("quality_score") is not None:
        payload["quality_score"] = float(item["quality_score"])
    if item.get("base_weight") is not None:
        payload["base_weight"] = float(item["base_weight"])
    if not payload["template_source"] and not payload.get("negative_template_source"):
        raise ValueError(f"library item {payload['namespace_path']} has no prompt")
    return payload


def _load_json_file(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        items = payload
        fragment = False
        role = path.stem.strip().casefold()
    elif isinstance(payload, Mapping):
        items = list(payload.get("items") or ())
        fragment = str(payload.get("component_kind") or "selectable").strip().casefold() == "fragment"
        role = None if fragment else str(payload.get("role") or path.stem).strip().casefold()
    else:
        raise ValueError(f"library file {path.name} must be an object or array")
    loaded: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"library file {path.name} item {index} must be an object")
        item_fragment = fragment or str(item.get("component_kind") or "").strip().casefold() == "fragment"
        item_role = None if item_fragment else str(item.get("role") or role or "").strip().casefold() or None
        loaded.append(_component_from_item(item, role=item_role, fragment=item_fragment))
    return loaded


def _load_json_components() -> list[dict[str, Any]]:
    if not _LIBRARY_DIR.is_dir():
        return []
    loaded: list[dict[str, Any]] = []
    for path in sorted(_LIBRARY_DIR.glob("*.json")):
        if path.name in _SKIP_LIBRARY_FILES:
            continue
        loaded.extend(_load_json_file(path))
    return loaded


def legacy_starter_components() -> list[dict[str, Any]]:
    """Pipe-delimited builtin set (132 items). JSON libraries are additive."""
    return copy.deepcopy(_legacy_components())


def starter_scene_sets() -> list[dict[str, Any]]:
    path = _LIBRARY_DIR / "scene_sets.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return copy.deepcopy(list(payload.get("sets") or ()))


def starter_prompt_bundle_catalog() -> dict[str, Any]:
    """Return the optional bundle catalog with an explicit load status.

    ``missing`` is the supported empty deployment state.  ``parse_failed``
    means a file exists but is not a valid contract document, while
    ``unsupported_version`` means the document declares a schema this build
    does not understand.  Both latter states remain empty to fail closed;
    keeping their reasons separate prevents an operator from mistaking a bad
    file for an intentionally uninstalled catalog.
    """

    path = _LIBRARY_DIR / "bundles.json"
    if not path.is_file():
        return {"status": "missing", "reason": "bundles_file_missing", "bundles": []}
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {"status": "parse_failed", "reason": "bundles_file_parse_failed", "bundles": []}
    if not isinstance(payload, Mapping):
        return {"status": "parse_failed", "reason": "bundles_document_must_be_object", "bundles": []}
    if type(payload.get("schema_version")) is not int or payload.get("schema_version") != PROMPT_BUNDLE_SCHEMA_VERSION:
        return {
            "status": "unsupported_version",
            "reason": "bundles_schema_version_unsupported",
            "bundles": [],
        }
    values = payload.get("bundles")
    if not isinstance(values, list) or any(not isinstance(item, Mapping) for item in values):
        return {"status": "parse_failed", "reason": "bundles_items_invalid", "bundles": []}
    return {
        "status": "ready",
        "reason": None,
        "bundles": copy.deepcopy([dict(item) for item in values]),
    }


def starter_prompt_bundles() -> list[dict[str, Any]]:
    """Read optional, identity-only Prompt Bundle definitions.

    ``bundles.json`` is an additive deployment input and may be absent.  A
    bundle definition names already-provisioned component identities and
    explicit immutable revisions; it never creates or copies prompt text.
    The API resolves those references against the authenticated project's
    catalog and returns an unavailable projection when a reference cannot be
    resolved.  Keeping this loader empty on an absent or malformed optional
    file lets deployments ship the contract before installing definitions.

    The proposed file shape is ``{"schema_version": 1, "bundles": [...]}``.
    Each item has ``id``, ``label``, optional ``description``/``party_size``,
    ``role_overrides`` (a list or role-keyed mapping), and ``fragments``.  A
    component reference uses ``namespace_path`` or ``component_id`` together
    with ``component_revision_id`` or numeric ``revision``.  The server owns
    the final component and revision identity projection.
    """

    catalog = starter_prompt_bundle_catalog()
    if catalog["status"] != "ready":
        return []
    return copy.deepcopy(catalog["bundles"])


# Short name retained for callers that use the library's existing
# ``starter_*`` naming without changing the canonical function above.
starter_bundles = starter_prompt_bundles


def starter_presets() -> list[dict[str, Any]]:
    path = _LIBRARY_DIR / "presets.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return copy.deepcopy(list(payload.get("items") or ()))


def starter_components() -> list[dict[str, Any]]:
    """毎回独立した入力を返し、呼び出し元の変更を共有しない。"""
    result = _legacy_components()
    existing = {item["namespace_path"] for item in result}
    for item in _load_json_components():
        if item["namespace_path"] in existing:
            continue
        existing.add(item["namespace_path"])
        result.append(copy.deepcopy(item))
    return result
