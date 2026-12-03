"""A bounded, deterministic DynamicPrompt-inspired template engine.

The implementation in this module is intentionally independent from any
upstream prompt library.  It accepts only the small syntax documented by the
Variation V2 contract and evaluates templates supplied by the caller.  In
particular, it never reads files, imports Python expressions, executes Jinja,
or performs network requests.  Wildcard/fragment resolution is an injected
database-backed callback.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_SOURCE_LENGTH = 100_000
MAX_AST_NODES = 10_000
MAX_REFERENCE_DEPTH = 32
MAX_EXPANDED_NODES = 100_000
MAX_VARIABLE_BINDINGS = 256
MAX_REFERENCE_ARGUMENTS = 64
MAX_SELECTED_VALUES = 32


class VariationProgramError(ValueError):
    """Base class for expected Variation Program failures."""

    code = "variation_program_invalid"

    def __init__(self, message: str = "variation program is invalid", *, detail: Any = None):
        self.detail = detail
        super().__init__(message)


class PromptTemplateSyntaxError(VariationProgramError):
    code = "variation_template_syntax_error"

    def __init__(self, message: str, *, source: str = "", offset: int = 0):
        self.offset = max(0, int(offset))
        self.line = source.count("\n", 0, self.offset) + 1
        line_start = source.rfind("\n", 0, self.offset) + 1
        self.column = self.offset - line_start + 1
        self.excerpt = source[max(0, self.offset - 32) : min(len(source), self.offset + 32)]
        super().__init__(message, detail={"offset": self.offset, "line": self.line, "column": self.column})


class PromptTemplateUnknownReferenceError(VariationProgramError):
    code = "variation_template_unknown_reference"

    def __init__(self, namespace_path: str):
        self.namespace_path = namespace_path
        super().__init__(f"unknown prompt reference: {namespace_path}")


class PromptTemplateReferenceCycleError(VariationProgramError):
    code = "variation_template_reference_cycle"

    def __init__(self, stack: Sequence[str]):
        self.stack = tuple(stack)
        super().__init__("prompt reference cycle detected")


class PromptTemplateExpansionLimitError(VariationProgramError):
    code = "variation_template_expansion_limit"


class PromptTemplateMissingParameterError(VariationProgramError):
    code = "variation_template_missing_parameter"

    def __init__(self, name: str, namespace_path: str | None = None):
        self.name = name
        self.namespace_path = namespace_path
        super().__init__(f"missing prompt parameter: {name}")


class PromptTemplateMissingVariableError(VariationProgramError):
    code = "variation_template_missing_variable"

    def __init__(self, name: str):
        self.name = name
        super().__init__(f"missing prompt variable: {name}")


class PromptTemplateFragmentOnlyError(VariationProgramError):
    code = "variation_template_unknown_reference"


class PromptChannel(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


class PromptEvaluationMode(StrEnum):
    ONCE = "once"
    EACH_USE = "each_use"


class PromptSampler(StrEnum):
    RANDOM = "random"
    # ``{@a|b}`` / ``__@path__``: deterministic enumeration by combination
    # ordinal.  Sequential nodes form a mixed-radix counter in render order so
    # ordinals 0..N-1 visit every combination exactly once.
    SEQUENTIAL = "sequential"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PromptTextNode(_StrictModel):
    kind: str = "text"
    text: str

    @model_validator(mode="after")
    def validate_kind(self) -> "PromptTextNode":
        if self.kind != "text":
            raise ValueError("PromptTextNode kind must be text")
        return self


class PromptInlineAtomNode(_StrictModel):
    kind: str = "atom"
    atom_key: str
    text_template: str
    category: str
    weight: float = Field(default=1.0, ge=-10, le=10)
    emits_text: bool = True
    labels: tuple[str, ...] = ()

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value == 0:
            raise ValueError("atom weight must be finite and non-zero")
        return value


class PromptSchemaTagNode(_StrictModel):
    kind: str = "schema_tag"
    tag_id: str
    weight: float = Field(default=1.0, ge=-10, le=10)

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value == 0:
            raise ValueError("schema tag weight must be finite and non-zero")
        return value


class PromptSequenceNode(_StrictModel):
    kind: str = "sequence"
    children: tuple["PromptNode", ...]
    separator: str = ""


class PromptChoiceOption(_StrictModel):
    value: "PromptNode"
    weight: float = Field(default=1.0, gt=0, le=1_000_000)

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("choice weight must be finite")
        return value


class PromptChoiceNode(_StrictModel):
    kind: str = "choice"
    options: tuple[PromptChoiceOption, ...] = Field(min_length=1, max_length=4096)
    min_select: int = Field(default=1, ge=0, le=32)
    max_select: int = Field(default=1, ge=0, le=32)
    separator: str = ", "
    without_replacement: bool = True
    sampler: PromptSampler = PromptSampler.RANDOM

    @model_validator(mode="after")
    def validate_selection(self) -> "PromptChoiceNode":
        if self.min_select > self.max_select:
            raise ValueError("choice min_select cannot exceed max_select")
        if self.max_select > len(self.options):
            raise ValueError("choice max_select exceeds option count")
        if self.max_select > MAX_SELECTED_VALUES:
            raise ValueError("choice selection exceeds limit")
        if self.sampler == PromptSampler.SEQUENTIAL and (self.min_select != 1 or self.max_select != 1):
            raise ValueError("sequential choice selects exactly one option")
        if self.sampler not in (PromptSampler.RANDOM, PromptSampler.SEQUENTIAL):
            raise ValueError("unsupported prompt sampler")
        if not self.without_replacement:
            raise ValueError("replacement sampling is not supported")
        return self


class PromptReferenceArgument(_StrictModel):
    name: str
    value: "PromptNode"


class PromptReferenceNode(_StrictModel):
    kind: str = "reference"
    namespace_path: str
    arguments: tuple[PromptReferenceArgument, ...] = ()
    # Excluded while random so ASTs/checksums of existing revisions are unchanged.
    sampler: PromptSampler = Field(default=PromptSampler.RANDOM, exclude_if=lambda value: value == PromptSampler.RANDOM)

    @field_validator("namespace_path")
    @classmethod
    def valid_path(cls, value: str) -> str:
        if not _NAMESPACE_RE.fullmatch(value):
            raise ValueError("invalid prompt reference path")
        return value.casefold()


class PromptBindNode(_StrictModel):
    kind: str = "bind"
    name: str
    expression: "PromptNode"
    mode: PromptEvaluationMode
    emit_value: bool = False


class PromptVariableNode(_StrictModel):
    kind: str = "variable"
    name: str
    default: "PromptNode | None" = None


class PromptConditionalNode(_StrictModel):
    kind: str = "conditional"
    when_all_labels: tuple[str, ...] = ()
    when_any_labels: tuple[str, ...] = ()
    when_none_labels: tuple[str, ...] = ()
    variable_equals: dict[str, str] = Field(default_factory=dict, max_length=32)
    then_node: "PromptNode"
    else_node: "PromptNode | None" = None


PromptNode = Union[
    PromptTextNode,
    PromptInlineAtomNode,
    PromptSchemaTagNode,
    PromptSequenceNode,
    PromptChoiceNode,
    PromptReferenceNode,
    PromptBindNode,
    PromptVariableNode,
    PromptConditionalNode,
]

for _model in (
    PromptSequenceNode,
    PromptChoiceOption,
    PromptReferenceArgument,
    PromptBindNode,
    PromptVariableNode,
    PromptConditionalNode,
):
    _model.model_rebuild(_types_namespace={"PromptNode": PromptNode})


class ParsedPromptTemplate(_StrictModel):
    source: str
    ast: PromptNode
    source_checksum: str
    ast_checksum: str


class PromptVariableTrace(_StrictModel):
    name: str
    mode: PromptEvaluationMode
    use_index: int = 0
    rendered_value: str
    source_component_revision_id: str = ""


class PromptReferenceTrace(_StrictModel):
    namespace_path: str
    arguments: dict[str, str] = Field(default_factory=dict)
    source_component_revision_id: str = ""
    resolved_component_revision_id: str | None = None
    rendered_value: str = ""


class PromptChoiceTrace(_StrictModel):
    node_path: str
    selected_indices: tuple[int, ...]
    selected_values: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()
    use_index: int = 0


class PromptEvaluationResult(_StrictModel):
    rendered_text: str
    variables: dict[str, str] = Field(default_factory=dict)
    variable_traces: tuple[PromptVariableTrace, ...] = ()
    reference_traces: tuple[PromptReferenceTrace, ...] = ()
    choice_traces: tuple[PromptChoiceTrace, ...] = ()
    expanded_nodes: int = 0
    # Product of sequential option counts seen while rendering (1 when none).
    sequential_cardinality: int = 1

    @property
    def text(self) -> str:
        return self.rendered_text

    def __str__(self) -> str:  # pragma: no cover - convenience for adapters
        return self.rendered_text


_NAMESPACE_RE = re.compile(
    r"^[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*$",
    re.IGNORECASE,
)
_VARIABLE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")
_ARGUMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_WEIGHT_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)::(.*)$", re.S)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _node_dict(node: PromptNode) -> Any:
    return node.model_dump(mode="json", exclude_none=False)


class PromptTemplateParser:
    """Hand-written parser for the bounded public template subset."""

    def __init__(self, *, max_source_length: int = MAX_SOURCE_LENGTH, max_ast_nodes: int = MAX_AST_NODES):
        self.max_source_length = max_source_length
        self.max_ast_nodes = max_ast_nodes
        self.source = ""
        self.pos = 0
        self.node_count = 0

    def parse(self, source: str) -> ParsedPromptTemplate:
        if not isinstance(source, str):
            raise PromptTemplateSyntaxError("template source must be a string")
        if len(source) > self.max_source_length:
            raise PromptTemplateExpansionLimitError("template source exceeds limit")
        if "\x00" in source:
            raise PromptTemplateSyntaxError("template source contains NUL", source=source)
        # Do not silently interpret Jinja-looking text as ordinary braces.
        for marker in ("{{", "}}", "{%", "%}"):
            if marker in source:
                raise PromptTemplateSyntaxError("unsupported Jinja syntax", source=source, offset=source.index(marker))
        self.source = source
        self.pos = 0
        self.node_count = 0
        ast = self._parse_sequence(stop=None)
        ast = self._compact(ast)
        dumped = _node_dict(ast)
        return ParsedPromptTemplate(
            source=source,
            ast=ast,
            source_checksum=hashlib.sha256(source.encode("utf-8")).hexdigest(),
            ast_checksum=hashlib.sha256(_canonical_json(dumped).encode("utf-8")).hexdigest(),
        )

    def _error(self, message: str, offset: int | None = None) -> PromptTemplateSyntaxError:
        return PromptTemplateSyntaxError(message, source=self.source, offset=self.pos if offset is None else offset)

    def _count(self) -> None:
        self.node_count += 1
        if self.node_count > self.max_ast_nodes:
            raise PromptTemplateExpansionLimitError("template AST exceeds limit")

    def _parse_sequence(self, stop: str | None) -> PromptNode:
        children: list[PromptNode] = []
        text: list[str] = []

        def flush() -> None:
            if text:
                self._count()
                children.append(PromptTextNode(text="".join(text)))
                text.clear()

        while self.pos < len(self.source):
            if stop is not None and self.source.startswith(stop, self.pos):
                break
            char = self.source[self.pos]
            if char == "\\":
                if self.pos + 1 >= len(self.source):
                    raise self._error("dangling escape")
                escaped = self.source[self.pos + 1]
                if escaped not in "{}|$_\\":
                    # Preserve unknown escapes as literal text; only the
                    # documented escape characters receive special meaning.
                    text.append("\\")
                    self.pos += 1
                    continue
                text.append(escaped)
                self.pos += 2
                continue
            if self.source.startswith("${", self.pos):
                flush()
                children.append(self._parse_variable())
                continue
            if char == "{":
                flush()
                children.append(self._parse_choice())
                continue
            if self.source.startswith("__", self.pos):
                # ``__`` is a reference only when a valid closing marker is
                # present.  A lone marker remains text, which is useful for
                # ordinary prose while malformed refs still fail closed when
                # they resemble a namespace path.
                end = self.source.find("__", self.pos + 2)
                if end >= 0:
                    candidate = self.source[self.pos + 2 : end]
                    if _REFERENCE_CONTENT_RE.fullmatch(candidate):
                        flush()
                        children.append(self._parse_reference())
                        continue
                if re.match(r"__@?[A-Za-z0-9][A-Za-z0-9_.\-/]*$", self.source[self.pos :]):
                    raise self._error("unclosed prompt reference")
                text.append("__")
                self.pos += 2
                continue
            if char == "}" and stop is None:
                raise self._error("unmatched closing brace")
            text.append(char)
            self.pos += 1
        if stop is not None and not self.source.startswith(stop, self.pos):
            raise self._error("unclosed template expression")
        flush()
        if not children:
            self._count()
            return PromptTextNode(text="")
        self._count()
        return PromptSequenceNode(children=tuple(children), separator="")

    def _compact(self, node: PromptNode) -> PromptNode:
        if isinstance(node, PromptSequenceNode) and len(node.children) == 1:
            return self._compact(node.children[0])
        return node

    def _read_balanced(self, opener: str, closer: str) -> str:
        if not self.source.startswith(opener, self.pos):
            raise self._error(f"expected {opener}")
        start = self.pos
        self.pos += len(opener)
        depth = 1
        body_start = self.pos
        while self.pos < len(self.source):
            if self.source[self.pos] == "\\":
                self.pos += 2
                continue
            if self.source.startswith("${", self.pos):
                # A nested variable contributes its own braces to the outer
                # expression; skip its balanced body without parsing it yet.
                self.pos += 2
                nested = 1
                while self.pos < len(self.source) and nested:
                    if self.source[self.pos] == "\\":
                        self.pos += 2
                        continue
                    if self.source.startswith("${", self.pos):
                        nested += 1
                        self.pos += 2
                        continue
                    if self.source[self.pos] == "}":
                        nested -= 1
                    self.pos += 1
                if nested:
                    raise self._error("unclosed nested variable", start)
                continue
            if self.source[self.pos] == opener:
                depth += 1
            elif self.source[self.pos] == closer:
                depth -= 1
                if depth == 0:
                    body = self.source[body_start : self.pos]
                    self.pos += len(closer)
                    return body
            self.pos += 1
        raise self._error("unclosed expression", start)

    def _parse_choice(self) -> PromptNode:
        body = self._read_balanced("{", "}")
        multiple_min = multiple_max = 1
        separator = ", "
        sampler = PromptSampler.RANDOM
        if body.startswith("@"):
            sampler = PromptSampler.SEQUENTIAL
            body = body[1:]
        # Split only at top-level delimiters; nested choices/references are
        # intentionally preserved for recursive parsing.
        marker, marker_index = self._find_top_level_marker(body, "$$")
        if marker_index >= 0:
            prefix = body[:marker_index].strip()
            rest = body[marker_index + 2 :]
            if "$$" in rest:
                second = rest.find("$$")
                separator = rest[:second]
                options_body = rest[second + 2 :]
            else:
                options_body = rest
            if re.fullmatch(r"\d+", prefix):
                multiple_min = multiple_max = int(prefix)
            else:
                range_match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", prefix)
                if not range_match:
                    raise self._error("invalid multiple-choice count")
                multiple_min, multiple_max = int(range_match.group(1)), int(range_match.group(2))
        else:
            options_body = body
        raw_options = self._split_top_level(options_body, "|")
        if not raw_options or any(option == "" for option in raw_options):
            raise self._error("choice must contain at least one option")
        if multiple_max > MAX_SELECTED_VALUES or multiple_min > multiple_max:
            raise self._error("choice selection exceeds limit")
        options: list[PromptChoiceOption] = []
        for raw in raw_options:
            weight = 1.0
            match = _WEIGHT_RE.match(raw)
            if match:
                weight = float(match.group(1))
                raw = match.group(2)
                if not math.isfinite(weight) or weight <= 0:
                    raise self._error("choice weight must be positive")
            subparser = PromptTemplateParser(max_source_length=self.max_source_length, max_ast_nodes=self.max_ast_nodes)
            # Preserve offsets only for the outer parser; nested parser errors
            # still carry a useful source-local position and code.
            parsed = subparser.parse(raw)
            self.node_count += subparser.node_count
            if self.node_count > self.max_ast_nodes:
                raise self._error("template AST exceeds limit")
            options.append(PromptChoiceOption(value=parsed.ast, weight=weight))
        if multiple_max > len(options):
            raise self._error("choice max exceeds option count")
        if sampler == PromptSampler.SEQUENTIAL and (multiple_min != 1 or multiple_max != 1):
            raise self._error("sequential choice selects exactly one option")
        self._count()
        return PromptChoiceNode(
            options=tuple(options),
            min_select=multiple_min,
            max_select=multiple_max,
            separator=separator,
            sampler=sampler,
        )

    def _parse_reference(self) -> PromptNode:
        start = self.pos
        if not self.source.startswith("__", self.pos):
            raise self._error("expected reference")
        end = self.source.find("__", self.pos + 2)
        if end < 0:
            raise self._error("unclosed reference")
        content = self.source[self.pos + 2 : end]
        self.pos = end + 2
        sampler = PromptSampler.RANDOM
        if content.startswith("@"):
            sampler = PromptSampler.SEQUENTIAL
            content = content[1:]
        # Parentheses belong to the reference, but a path may not contain
        # arbitrary punctuation or an expression outside the argument list.
        path = content
        args_body: str | None = None
        if "(" in content:
            open_index = content.find("(")
            if not content.endswith(")"):
                raise self._error("invalid reference arguments", start)
            path, args_body = content[:open_index], content[open_index + 1 : -1]
        path = path.strip().casefold()
        if not _NAMESPACE_RE.fullmatch(path):
            raise self._error("invalid reference namespace path", start)
        arguments: list[PromptReferenceArgument] = []
        if args_body:
            for part in self._split_top_level(args_body, ","):
                if "=" not in part:
                    raise self._error("reference argument requires name=value", start)
                name, value = part.split("=", 1)
                name = name.strip()
                if not _ARGUMENT_RE.fullmatch(name):
                    raise self._error("invalid reference argument name", start)
                if not value.strip():
                    raise self._error("reference argument value is empty", start)
                nested = PromptTemplateParser(max_source_length=self.max_source_length, max_ast_nodes=self.max_ast_nodes)
                parsed = nested.parse(value.strip())
                self.node_count += nested.node_count
                if self.node_count > self.max_ast_nodes:
                    raise self._error("template AST exceeds limit")
                arguments.append(PromptReferenceArgument(name=name, value=parsed.ast))
                if len(arguments) > MAX_REFERENCE_ARGUMENTS:
                    raise PromptTemplateExpansionLimitError("too many reference arguments")
        self._count()
        return PromptReferenceNode(namespace_path=path, arguments=tuple(arguments), sampler=sampler)

    def _parse_variable(self) -> PromptNode:
        start = self.pos
        body = self._read_balanced("${", "}")
        body = body.strip()
        if not body:
            raise self._error("empty variable expression", start)
        # Operators are searched at top level so a nested ``${x}`` in a
        # parameterized reference is not confused with the outer assignment.
        operator, index = self._find_assignment_operator(body)
        if operator is None:
            if not _VARIABLE_RE.fullmatch(body):
                raise self._error("invalid variable name", start)
            self._count()
            return PromptVariableNode(name=body)
        name = body[:index].strip()
        expression = body[index + len(operator) :].strip()
        if not _VARIABLE_RE.fullmatch(name):
            raise self._error("invalid variable name", start)
        if not expression:
            raise self._error("variable expression is empty", start)
        # Expressions are deliberately data-only.  A few punctuation marks
        # are unambiguous Python/operator syntax and are rejected rather than
        # being silently treated as a literal expression.
        # A slash is part of a namespaced reference path (for example
        # ``__colors/cool__``), so it is intentionally allowed here.  Other
        # arithmetic/comparison/script punctuation is rejected fail-closed.
        if re.search(r"[+*%<>&;]|\b(?:import|lambda|for|while|if|else|True|False|None)\b", expression):
            raise self._error("unsupported expression syntax", start)
        nested = PromptTemplateParser(max_source_length=self.max_source_length, max_ast_nodes=self.max_ast_nodes)
        parsed = nested.parse(expression)
        self.node_count += nested.node_count
        if self.node_count > self.max_ast_nodes:
            raise self._error("template AST exceeds limit")
        self._count()
        if operator == ":":
            return PromptVariableNode(name=name, default=parsed.ast)
        return PromptBindNode(
            name=name,
            expression=parsed.ast,
            mode=PromptEvaluationMode.ONCE if operator == "=!" else PromptEvaluationMode.EACH_USE,
            emit_value=False,
        )

    @staticmethod
    def _find_assignment_operator(body: str) -> tuple[str | None, int]:
        depth = 0
        i = 0
        while i < len(body):
            if body[i] == "\\":
                i += 2
                continue
            if body.startswith("${", i):
                depth += 1
                i += 2
                continue
            if body[i] == "}" and depth:
                depth -= 1
                i += 1
                continue
            if depth == 0:
                if body.startswith("=!", i):
                    return "=!", i
                if body[i] == "=":
                    return "=", i
                if body[i] == ":":
                    return ":", i
            i += 1
        return None, -1

    @staticmethod
    def _find_top_level_marker(value: str, marker: str) -> tuple[str, int]:
        depth_brace = depth_paren = 0
        i = 0
        while i <= len(value) - len(marker):
            if value[i] == "\\":
                i += 2
                continue
            if value.startswith("${", i):
                depth_brace += 1
                i += 2
                continue
            if value[i] == "{" or value.startswith("__", i):
                depth_brace += 1
            elif value[i] == "}" and depth_brace:
                depth_brace -= 1
            elif value[i] == "(":
                depth_paren += 1
            elif value[i] == ")" and depth_paren:
                depth_paren -= 1
            if depth_brace == 0 and depth_paren == 0 and value.startswith(marker, i):
                return marker, i
            i += 1
        return marker, -1

    @staticmethod
    def _split_top_level(value: str, delimiter: str) -> list[str]:
        parts: list[str] = []
        start = 0
        brace = paren = 0
        i = 0
        while i < len(value):
            if value[i] == "\\":
                i += 2
                continue
            if value.startswith("${", i):
                brace += 1
                i += 2
                continue
            if value[i] == "{":
                brace += 1
            elif value[i] == "}" and brace:
                brace -= 1
            elif value[i] == "(":
                paren += 1
            elif value[i] == ")" and paren:
                paren -= 1
            if brace == 0 and paren == 0 and value.startswith(delimiter, i):
                parts.append(value[start:i])
                i += len(delimiter)
                start = i
                continue
            i += 1
        parts.append(value[start:])
        return parts


_REFERENCE_CONTENT_RE = re.compile(
    r"@?[A-Za-z0-9][A-Za-z0-9_.\-/]*(?:\([A-Za-z0-9_.\-,= $:{}!|\\/]+\))?",
    re.S,
)


def parse_prompt_template(source: str, *, max_source_length: int = MAX_SOURCE_LENGTH) -> ParsedPromptTemplate:
    return PromptTemplateParser(max_source_length=max_source_length).parse(source)


@dataclass
class _Binding:
    mode: PromptEvaluationMode
    expression: PromptNode | None = None
    value: str | None = None
    use_index: int = 0


@dataclass
class _EvaluationState:
    master_seed: int | str = 0
    combination_ordinal: int = 0
    stage_id: str = ""
    slot_index: int | None = None
    component_revision_id: str = ""
    resolver: Any = None
    parameters: dict[str, str] = field(default_factory=dict)
    variables: dict[str, _Binding] = field(default_factory=dict)
    labels: set[str] = field(default_factory=set)
    source_component_revision_id: str = ""
    variable_traces: list[PromptVariableTrace] = field(default_factory=list)
    reference_traces: list[PromptReferenceTrace] = field(default_factory=list)
    choice_traces: list[PromptChoiceTrace] = field(default_factory=list)
    reference_stack: list[str] = field(default_factory=list)
    node_count: int = 0
    max_reference_depth: int = MAX_REFERENCE_DEPTH
    max_expanded_nodes: int = MAX_EXPANDED_NODES
    max_variable_bindings: int = MAX_VARIABLE_BINDINGS
    # Mixed-radix place value for sequential nodes, and a one-shot request
    # that the next choice (the top of a ``__@path__`` fragment) enumerates.
    sequential_radix: int = 1
    sequential_next: bool = False

    def sequential_index(self, size: int) -> int:
        index = (self.combination_ordinal // self.sequential_radix) % size
        self.sequential_radix *= size
        return index

    def path(self, node_path: str, use_index: int = 0) -> str:
        slot = "scene" if self.slot_index is None else str(self.slot_index)
        return (
            f"{self.master_seed}:combination:{self.combination_ordinal}:stage:{self.stage_id}:"
            f"slot:{slot}:component:{self.component_revision_id}:node:{node_path}:use:{use_index}"
        )

    def tick(self) -> None:
        self.node_count += 1
        if self.node_count > self.max_expanded_nodes:
            raise PromptTemplateExpansionLimitError("template expansion exceeds limit")


def _unit_interval(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big")
    return (raw + 0.5) / 2**64


def _weighted_indices(options: Sequence[PromptChoiceOption], count: int, key: str) -> tuple[int, ...]:
    if count <= 0:
        return ()
    ranked: list[tuple[float, int]] = []
    for index, option in enumerate(options):
        u = max(_unit_interval(f"{key}:option:{index}"), 1e-15)
        ranked.append((-math.log(u) / option.weight, index))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return tuple(index for _, index in ranked[:count])


def _call_resolver(resolver: Any, path: str, arguments: Mapping[str, str], state: _EvaluationState) -> Any:
    if resolver is None:
        raise PromptTemplateUnknownReferenceError(path)
    if isinstance(resolver, Mapping):
        if path not in resolver:
            # Namespace keys are canonical; accepting a casefolded lookup is
            # useful for callers that keep DB keys in a case-sensitive map.
            found = next((key for key in resolver if str(key).casefold() == path), None)
            if found is None:
                raise PromptTemplateUnknownReferenceError(path)
            value = resolver[found]
        else:
            value = resolver[path]
        if arguments:
            if isinstance(value, Mapping):
                value = {**value, "_arguments": dict(arguments)}
            else:
                value = {"value": value, "_arguments": dict(arguments)}
        return value
    if not callable(resolver):
        raise PromptTemplateUnknownReferenceError(path)
    for call in (
        lambda: resolver(path, dict(arguments), state),
        lambda: resolver(path, dict(arguments)),
        lambda: resolver(path),
    ):
        try:
            return call()
        except TypeError:
            continue
    raise PromptTemplateUnknownReferenceError(path)


def _render_resolved_value(value: Any, state: _EvaluationState, node_path: str) -> str:
    if isinstance(value, PromptEvaluationResult):
        return value.rendered_text
    if isinstance(value, ParsedPromptTemplate):
        return _render_node(value.ast, state, node_path)
    if isinstance(value, BaseModel) and getattr(value, "kind", None):
        return _render_node(value, state, node_path)
    if isinstance(value, str):
        parsed = parse_prompt_template(value)
        return _render_node(parsed.ast, state, node_path)
    if isinstance(value, Mapping):
        # Parameterized fragment resolvers may return the selected revision
        # together with evaluated call arguments.  Arguments are local typed
        # values for this expansion (not a new binding and never executable
        # code), so expose them as temporary once-values while rendering the
        # fragment and restore the caller environment afterwards.
        arguments = value.get("_arguments")
        restore: dict[str, _Binding | None] = {}
        if isinstance(arguments, Mapping):
            for name, argument in arguments.items():
                key = str(name)
                restore[key] = state.variables.get(key)
                state.variables[key] = _Binding(mode=PromptEvaluationMode.ONCE, value=str(argument))
        if "node" in value:
            try:
                return _render_resolved_value(value["node"], state, node_path)
            finally:
                for key, previous in restore.items():
                    if previous is None:
                        state.variables.pop(key, None)
                    else:
                        state.variables[key] = previous
        try:
            for key in ("template_source", "template", "source", "value", "text"):
                if key in value:
                    return _render_resolved_value(value[key], state, node_path)
            raise PromptTemplateUnknownReferenceError(str(value)[:80])
        finally:
            for key, previous in restore.items():
                if previous is None:
                    state.variables.pop(key, None)
                else:
                    state.variables[key] = previous
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        choices: list[tuple[Any, float, str]] = []
        for index, item in enumerate(value):
            weight = 1.0
            stable_id = str(index)
            candidate = item
            if isinstance(item, Mapping):
                candidate = item.get("value", item.get("template", item.get("source", item.get("text", item))))
                weight = float(item.get("weight", item.get("base_weight", 1.0)))
                stable_id = str(item.get("id", item.get("revision_id", index)))
            if not math.isfinite(weight) or weight <= 0:
                continue
            choices.append((candidate, weight, stable_id))
        if not choices:
            raise PromptTemplateUnknownReferenceError(node_path)
        # Stable IDs ensure DB row order does not affect sampling.  Equal IDs
        # are broken by canonical value, not insertion order.
        choices.sort(key=lambda item: (item[2], _canonical_json(item[0]) if not isinstance(item[0], str) else item[0]))
        if state.sequential_next:
            state.sequential_next = False
            selected = choices[state.sequential_index(len(choices))][0]
            return _render_resolved_value(selected, state, node_path + "/selected")
        ranked: list[tuple[float, int]] = []
        for index, (_, weight, stable_id) in enumerate(choices):
            u = max(_unit_interval(f"{state.path(node_path)}:reference:{stable_id}:{index}"), 1e-15)
            ranked.append((-math.log(u) / weight, index))
        ranked.sort(key=lambda pair: pair[0])
        selected = choices[ranked[0][1]][0]
        return _render_resolved_value(selected, state, node_path + "/selected")
    return str(value)


def _render_node(node: PromptNode, state: _EvaluationState, node_path: str = "0") -> str:
    state.tick()
    if isinstance(node, PromptTextNode):
        return node.text
    if isinstance(node, PromptInlineAtomNode):
        return node.text_template if node.emits_text else ""
    if isinstance(node, PromptSchemaTagNode):
        # Schema tag rendering is supplied by the Program compiler through a
        # resolver mapping under ``schema:<tag_id>``.  Unknown tags remain a
        # hard error instead of silently dropping an atom.
        if isinstance(state.resolver, Mapping):
            value = state.resolver.get(f"schema:{node.tag_id}")
            if value is not None:
                return _render_resolved_value(value, state, node_path)
        raise PromptTemplateUnknownReferenceError(f"schema:{node.tag_id}")
    if isinstance(node, PromptSequenceNode):
        values = [_render_node(child, state, f"{node_path}.{index}") for index, child in enumerate(node.children)]
        return node.separator.join(values)
    if isinstance(node, PromptChoiceNode) and (node.sampler == PromptSampler.SEQUENTIAL or (state.sequential_next and node.min_select == node.max_select == 1)):
        state.sequential_next = False
        index = state.sequential_index(len(node.options))
        value = _render_node(node.options[index].value, state, f"{node_path}.{index}")
        state.choice_traces.append(
            PromptChoiceTrace(node_path=node_path, selected_indices=(index,), selected_values=(value,), weights=(node.options[index].weight,), use_index=0)
        )
        return value
    if isinstance(node, PromptChoiceNode):
        state.sequential_next = False
        use_index = 0
        count = node.min_select if node.min_select == node.max_select else int(
            _unit_interval(state.path(node_path, 0)) * (node.max_select - node.min_select + 1)
        ) + node.min_select
        indices = _weighted_indices(node.options, count, state.path(node_path, use_index))
        values = tuple(_render_node(node.options[index].value, state, f"{node_path}.{index}") for index in indices)
        state.choice_traces.append(
            PromptChoiceTrace(
                node_path=node_path,
                selected_indices=indices,
                selected_values=values,
                weights=tuple(node.options[index].weight for index in indices),
                use_index=use_index,
            )
        )
        return node.separator.join(values)
    if isinstance(node, PromptReferenceNode):
        if node.namespace_path in state.reference_stack:
            raise PromptTemplateReferenceCycleError((*state.reference_stack, node.namespace_path))
        if len(state.reference_stack) >= state.max_reference_depth:
            raise PromptTemplateExpansionLimitError("prompt reference depth exceeds limit")
        arguments: dict[str, str] = {}
        for argument in node.arguments:
            arguments[argument.name] = _render_node(argument.value, state, f"{node_path}.arg.{argument.name}")
        state.reference_stack.append(node.namespace_path)
        prior_variables = state.variables
        try:
            resolved = _call_resolver(state.resolver, node.namespace_path, arguments, state)
            # Parameterized fragments receive literal/variable arguments as
            # temporary once-bound variables.  This keeps the fragment's own
            # default syntax (`${accent:white}`) useful while allowing
            # `__outfit/all(accent=${accent})__` to override it safely.
            if isinstance(resolved, Mapping) and resolved.get("_arguments"):
                state.variables = dict(state.variables)
                for name, value in dict(resolved.get("_arguments", {})).items():
                    state.variables[str(name)] = _Binding(mode=PromptEvaluationMode.ONCE, value=str(value))
            state.sequential_next = node.sampler == PromptSampler.SEQUENTIAL
            rendered = _render_resolved_value(resolved, state, node_path)
        finally:
            state.sequential_next = False
            state.variables = prior_variables
            state.reference_stack.pop()
        resolved_id = None
        if isinstance(resolved, Mapping):
            resolved_id = resolved.get("revision_id") or resolved.get("component_revision_id")
        state.reference_traces.append(
            PromptReferenceTrace(
                namespace_path=node.namespace_path,
                arguments=arguments,
                source_component_revision_id=state.source_component_revision_id,
                resolved_component_revision_id=str(resolved_id) if resolved_id is not None else None,
                rendered_value=rendered,
            )
        )
        return rendered
    if isinstance(node, PromptBindNode):
        if node.name not in state.variables and len(state.variables) >= state.max_variable_bindings:
            raise PromptTemplateExpansionLimitError("variable binding count exceeds limit")
        binding = state.variables.get(node.name)
        if node.mode == PromptEvaluationMode.ONCE:
            if binding is None or binding.value is None or binding.mode != PromptEvaluationMode.ONCE:
                value = _render_node(node.expression, state, f"{node_path}.bind")
                state.variables[node.name] = _Binding(mode=node.mode, expression=node.expression, value=value)
            else:
                value = binding.value
            state.variable_traces.append(
                PromptVariableTrace(
                    name=node.name,
                    mode=node.mode,
                    use_index=0,
                    rendered_value=value,
                    source_component_revision_id=state.source_component_revision_id,
                )
            )
            return value if node.emit_value else ""
        state.variables[node.name] = _Binding(mode=node.mode, expression=node.expression)
        value = _render_node(node.expression, state, f"{node_path}.bind")
        state.variables[node.name].value = value
        state.variable_traces.append(
            PromptVariableTrace(
                name=node.name,
                mode=node.mode,
                use_index=0,
                rendered_value=value,
                source_component_revision_id=state.source_component_revision_id,
            )
        )
        return value if node.emit_value else ""
    if isinstance(node, PromptVariableNode):
        binding = state.variables.get(node.name)
        if binding is None:
            if node.default is None:
                raise PromptTemplateMissingVariableError(node.name)
            value = _render_node(node.default, state, f"{node_path}.default")
            state.variable_traces.append(
                PromptVariableTrace(
                    name=node.name,
                    mode=PromptEvaluationMode.ONCE,
                    use_index=0,
                    rendered_value=value,
                    source_component_revision_id=state.source_component_revision_id,
                )
            )
            return value
        if binding.mode == PromptEvaluationMode.ONCE:
            value = binding.value or ""
            use_index = 0
        else:
            binding.use_index += 1
            use_index = binding.use_index
            if binding.expression is None:
                value = binding.value or ""
            else:
                value = _render_node(binding.expression, state, f"{node_path}.each_use.{use_index}")
            binding.value = value
        state.variable_traces.append(
            PromptVariableTrace(
                name=node.name,
                mode=binding.mode,
                use_index=use_index,
                rendered_value=value,
                source_component_revision_id=state.source_component_revision_id,
            )
        )
        return value
    if isinstance(node, PromptConditionalNode):
        labels = state.labels
        if node.when_all_labels and not set(node.when_all_labels) <= labels:
            return _render_node(node.else_node, state, f"{node_path}.else") if node.else_node else ""
        if node.when_any_labels and not labels.intersection(node.when_any_labels):
            return _render_node(node.else_node, state, f"{node_path}.else") if node.else_node else ""
        if node.when_none_labels and labels.intersection(node.when_none_labels):
            return _render_node(node.else_node, state, f"{node_path}.else") if node.else_node else ""
        for name, expected in node.variable_equals.items():
            binding = state.variables.get(name)
            if binding is None or (binding.value or "") != expected:
                return _render_node(node.else_node, state, f"{node_path}.else") if node.else_node else ""
        return _render_node(node.then_node, state, f"{node_path}.then")
    raise PromptTemplateSyntaxError(f"unsupported AST node: {type(node).__name__}")


def evaluate_prompt_template(
    template: str | ParsedPromptTemplate | PromptNode,
    *,
    resolver: Any = None,
    master_seed: int | str = 0,
    combination_ordinal: int = 0,
    stage_id: str = "",
    slot_index: int | None = None,
    component_revision_id: str = "",
    source_component_revision_id: str | None = None,
    parameters: Mapping[str, Any] | None = None,
    variables: Mapping[str, Any] | None = None,
    labels: Iterable[str] = (),
    max_reference_depth: int = MAX_REFERENCE_DEPTH,
    max_expanded_nodes: int = MAX_EXPANDED_NODES,
    max_variable_bindings: int = MAX_VARIABLE_BINDINGS,
) -> PromptEvaluationResult:
    if isinstance(template, str):
        parsed = parse_prompt_template(template)
        node = parsed.ast
    elif isinstance(template, ParsedPromptTemplate):
        node = template.ast
    else:
        node = template
    env: dict[str, _Binding] = {}
    for name, value in (variables or {}).items():
        if not _VARIABLE_RE.fullmatch(str(name)):
            raise PromptTemplateMissingVariableError(str(name))
        env[str(name)] = _Binding(mode=PromptEvaluationMode.ONCE, value=str(value))
    state = _EvaluationState(
        master_seed=master_seed,
        combination_ordinal=combination_ordinal,
        stage_id=stage_id,
        slot_index=slot_index,
        component_revision_id=component_revision_id,
        resolver=resolver,
        parameters={str(key): str(value) for key, value in (parameters or {}).items()},
        variables=env,
        labels={str(value) for value in labels},
        source_component_revision_id=source_component_revision_id or component_revision_id,
        max_reference_depth=max_reference_depth,
        max_expanded_nodes=max_expanded_nodes,
        max_variable_bindings=max_variable_bindings,
    )
    rendered = _render_node(node, state)
    return PromptEvaluationResult(
        rendered_text=rendered,
        variables={name: binding.value or "" for name, binding in state.variables.items()},
        variable_traces=tuple(state.variable_traces),
        reference_traces=tuple(state.reference_traces),
        choice_traces=tuple(state.choice_traces),
        expanded_nodes=state.node_count,
        sequential_cardinality=state.sequential_radix,
    )


def render_prompt_template(template: str | ParsedPromptTemplate | PromptNode, **kwargs: Any) -> str:
    return evaluate_prompt_template(template, **kwargs).rendered_text


__all__ = [
    "MAX_AST_NODES",
    "MAX_EXPANDED_NODES",
    "MAX_REFERENCE_ARGUMENTS",
    "MAX_REFERENCE_DEPTH",
    "MAX_SELECTED_VALUES",
    "MAX_SOURCE_LENGTH",
    "ParsedPromptTemplate",
    "PromptBindNode",
    "PromptChannel",
    "PromptChoiceNode",
    "PromptChoiceOption",
    "PromptChoiceTrace",
    "PromptConditionalNode",
    "PromptEvaluationMode",
    "PromptEvaluationResult",
    "PromptInlineAtomNode",
    "PromptNode",
    "PromptReferenceArgument",
    "PromptReferenceNode",
    "PromptReferenceTrace",
    "PromptSampler",
    "PromptSchemaTagNode",
    "PromptSequenceNode",
    "PromptTemplateExpansionLimitError",
    "PromptTemplateFragmentOnlyError",
    "PromptTemplateMissingParameterError",
    "PromptTemplateMissingVariableError",
    "PromptTemplateParser",
    "PromptTemplateReferenceCycleError",
    "PromptTemplateSyntaxError",
    "PromptTemplateUnknownReferenceError",
    "PromptTextNode",
    "PromptVariableNode",
    "PromptVariableTrace",
    "VariationProgramError",
    "evaluate_prompt_template",
    "parse_prompt_template",
    "render_prompt_template",
]
