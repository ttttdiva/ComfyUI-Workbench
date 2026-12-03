from __future__ import annotations

import pytest
from pydantic import ValidationError

from generation_studio.canvas import (
    CanvasEdge,
    CanvasGraph,
    CanvasGroup,
    CanvasNode,
    CanvasSourceBinding,
    validate_canvas_graph,
)


def _node(node_id: str, kind: str = "image") -> CanvasNode:
    return CanvasNode(node_id=node_id, kind=kind, title=node_id)


def test_canvas_ids_and_source_prefixes_are_typed() -> None:
    node = _node("cvn_aaaaaaaaaaaa")
    assert node.node_id.startswith("cvn_")
    edge = CanvasEdge(edge_id="cve2_aaaaaaaaaaaa", source_node_id=node.node_id, target_node_id="cvn_bbbbbbbbbbbb", relation="depends_on")
    assert edge.edge_id.startswith("cve2_")
    with pytest.raises(ValidationError):
        CanvasSourceBinding(source_type="asset", source_id="outv_aaaaaaaaaaaa")


def test_canvas_source_label_is_typed_and_rejects_unsafe_content() -> None:
    binding = CanvasSourceBinding(
        source_type="output_version",
        source_id="outv_aaaaaaaaaaaa",
        label="Storyboard scene output",
    )
    assert binding.label == "Storyboard scene output"
    with pytest.raises(ValueError):
        CanvasSourceBinding(
            source_type="output_version",
            source_id="outv_aaaaaaaaaaaa",
            label="C:\\private\\output.png",
        )


def test_safe_payload_rejects_secrets_paths_and_raw_graph() -> None:
    with pytest.raises(ValueError):
        CanvasNode(node_id="cvn_aaaaaaaaaaaa", kind="image", title="x", payload={"api_key": "nope"})
    with pytest.raises(ValueError):
        CanvasNode(node_id="cvn_aaaaaaaaaaaa", kind="image", title="x", payload={"raw_graph": {}})
    with pytest.raises(ValueError):
        CanvasNode(node_id="cvn_aaaaaaaaaaaa", kind="image", title="C:\\private\\source.png")


def test_graph_bounds_endpoints_groups_and_cycles() -> None:
    a, b = _node("cvn_aaaaaaaaaaaa"), _node("cvn_bbbbbbbbbbbb")
    edge = CanvasEdge(edge_id="cve2_aaaaaaaaaaaa", source_node_id=a.node_id, target_node_id=b.node_id, relation="depends_on")
    graph = CanvasGraph(nodes=(a, b), edges=(edge,))
    assert validate_canvas_graph(graph) == graph
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(a,), edges=(edge,))
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(a, b), edges=(edge, CanvasEdge(edge_id="cve2_bbbbbbbbbbbb", source_node_id=b.node_id, target_node_id=a.node_id, relation="reference")))
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(a, b), groups=(CanvasGroup(group_id="cvg_aaaaaaaaaaaa", title="g", node_ids=("cvn_cccccccccccc",)),))


def test_duplicate_nodes_edges_and_unknown_group_are_rejected() -> None:
    a = _node("cvn_aaaaaaaaaaaa")
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(a, a))
    edge_a = CanvasEdge(edge_id="cve2_aaaaaaaaaaaa", source_node_id=a.node_id, target_node_id="cvn_bbbbbbbbbbbb", relation="depends_on")
    edge_b = edge_a.model_copy(update={"edge_id": "cve2_bbbbbbbbbbbb"})
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(a, _node("cvn_bbbbbbbbbbbb")), edges=(edge_a, edge_b))
    with pytest.raises(ValueError):
        CanvasGraph(nodes=(CanvasNode(node_id="cvn_aaaaaaaaaaaa", kind="image", title="x", group_id="cvg_aaaaaaaaaaaa"),))
