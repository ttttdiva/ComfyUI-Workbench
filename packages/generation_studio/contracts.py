"""Stable Pydantic contracts shared by API clients and worker evidence."""

from .domain import (
    AssetMetadata,
    AssetState,
    ExecutionManifest,
    OutputDecision,
    OutputVersion,
    RunSnapshot,
    RunStatus,
    ScopeContext,
    SourceRef,
    SourceRefType,
    StructuredCommand,
)

__all__ = [
    "AssetMetadata",
    "AssetState",
    "ExecutionManifest",
    "OutputDecision",
    "OutputVersion",
    "RunSnapshot",
    "RunStatus",
    "ScopeContext",
    "SourceRef",
    "SourceRefType",
    "StructuredCommand",
]
