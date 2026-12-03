"""Server-owned bounded DrawingPlan wire schema (candidate)."""
import json

from .storyboard_prompt_contract import DRAWING_PLAN_REQUEST_PHRASE


def is_drawing_plan_request(purpose, text):
    return purpose == "image_prompt" and isinstance(text, str) and text.startswith(DRAWING_PLAN_REQUEST_PHRASE + ".")


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def _array(item):
    return {"type": "array", "items": item, "maxItems": 512}


def _string():
    return {"type": "string", "maxLength": 16000}


def _integer():
    return {"type": "integer", "minimum": 0, "maximum": 2147483647}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


def _plan_schema():
    span = _object(episode_id=_string(), start=_integer(), end=_integer(), text_sha256=_string())
    material = _object(id=_string(), revision={"anyOf": [_integer(), _string()]})
    character = _object(id=_string(), name=_string(), appearance=_string(), material_refs=_array(material))
    speaker = {"anyOf": [_string(), {"type": "null"}]}
    utterance = _object(id=_string(), source_ranges=_array(span), kind=_enum("spoken", "inner", "quotation", "unknown"), speaker_character_id=speaker)
    appearance = _object(id=_string(), character_id=_string(), action=_string(), expression=_string(), clothing=_string(), props=_string(), placement=_string(), source_ranges=_array(span))
    utterance_span = _object(utterance_id=_string(), start=_integer(), end=_integer())
    dialogue = _object(id=_string(), text=_string(), kind=_enum("spoken", "inner", "quotation", "unknown"), speaker_character_id=speaker, utterance_spans=_array(utterance_span), placement=_string())
    panel = _object(id=_string(), reading_order=_integer(), purpose=_string(), instant=_string(), composition=_string(), source_ranges=_array(span), appearances=_array(appearance), dialogues=_array(dialogue))
    page = _object(id=_string(), ordinal=_integer(), reading_direction=_string(), layout=_string(), panels=_array(panel))
    decision = _object(id=_string(), action=_enum("preserve", "shorten", "merge", "omit", "addition"), source_ranges=_array(span), utterance_ids=_array(_string()), target_ids=_array(_string()), reason=_string())
    unconfirmed = _object(utterance_id=_string(), reason=_string())
    return _object(schema=_enum("drawing_plan.v1"), plan_id=_string(), title=_string(), mode=_enum("manga", "illustration"), render_method=_enum("page_direct", "individual_panels"), dialogue_policy=_enum("faithful", "preserve_all"), source_ranges=_array(span), characters=_array(character), utterances=_array(utterance), pages=_array(page), adaptation_decisions=_array(decision), utterance_inventory_status=_enum("partial", "confirmed"), unconfirmed_utterances=_array(unconfirmed))


def wire_schema():
    return _object(positive=_plan_schema(), negative=_string(), notes=_array(_string()), suggestions=_array(_string()))


def _matches(value, schema, depth=0, budget=None):
    if budget is None:
        budget = [0, 0]
    budget[0] += 1
    if budget[0] > 4096 or depth > 20:
        return False
    if "anyOf" in schema:
        return any(_matches(value, item, depth + 1, budget) for item in schema["anyOf"])
    kind = schema.get("type")
    if kind == "null":
        return value is None
    if kind == "string":
        if type(value) is not str or len(value) > schema.get("maxLength", 16000):
            return False
        budget[1] += len(value)
        return budget[1] <= 16000 and ("enum" not in schema or value in schema["enum"])
    if kind == "integer":
        return type(value) is int and schema.get("minimum", 0) <= value <= schema.get("maximum", 2147483647)
    if kind == "array":
        return type(value) is list and len(value) <= schema.get("maxItems", 512) and all(_matches(x, schema["items"], depth + 1, budget) for x in value)
    if kind == "object":
        props = schema["properties"]
        return type(value) is dict and len(value) == len(props) and set(value) == set(props) and all(_matches(value[key], sub, depth + 1, budget) for key, sub in props.items())
    return False


def serialize_wire_plan(value):
    if not _matches(value, _plan_schema()):
        raise ValueError("drawing plan wire object is invalid")
    try:
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        serialized.encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError) as exc:
        raise ValueError("drawing plan wire object is invalid") from exc
    if len(serialized) > 16000:
        raise ValueError("drawing plan wire object exceeds the typed output bound")
    return serialized
