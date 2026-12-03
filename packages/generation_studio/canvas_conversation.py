"""既存Canvas revision/AssistantTurnをplannerへ渡す、bytesを含まないadapter。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .assistant_editing import CompiledAssistantContext


def compile_canvas_context(revision: Any, selected_ids: Sequence[str], turns: Sequence[Any]) -> dict[str, Any]:
    nodes = {node.node_id: node for node in revision.graph.nodes}
    selected = []
    pins = []
    for index, node_id in enumerate(selected_ids):
        node = nodes[node_id]
        payload = node.payload
        branch_source = payload.get("branch_source_binding")
        mask_id = payload.get("branch_mask_asset_id")
        if mask_id:
            pins.append({"node_id": node_id, "source_id": mask_id,
                         "checksum": payload.get("branch_mask_checksum"), "relation": "mask"})
        if isinstance(branch_source, dict):
            pins.append({"node_id": node_id, "source_id": branch_source.get("source_id"),
                         "checksum": branch_source.get("source_checksum"), "relation": "branch_source"})
        semantic = CompiledAssistantContext._semantic_tree(payload)
        refs = []
        for edge in revision.graph.edges:
            if edge.target_node_id != node_id:
                continue
            source = nodes.get(edge.source_node_id)
            refs.append({"relation": edge.relation, "kind": source.kind if source else "reference", "pinned": bool(edge.bound_source_checksum)})
            pins.append({"node_id": node_id, "source_id": edge.bound_source_id, "checksum": edge.bound_source_checksum})
        output = node.current_output
        if output:
            pins.append({"node_id": node_id, "source_id": output.source_id, "checksum": output.source_checksum})
        # マスク/領域の参照有無は意味情報、opaque identityはdurable pinだけ。
        selected.append({
            "ordinal": index + 1, "kind": node.kind,
            "title": CompiledAssistantContext._scrub_text(node.title)[:200],
            "instruction": CompiledAssistantContext._scrub_text(node.instruction)[:4000],
            "settings": semantic,
            "output": {"kind": output.source_type, "pinned": bool(output.source_checksum)} if output else None,
            "references": refs[:16],
            "mask_present": bool(mask_id),
            "execution_kind": node.execution.kind if node.execution else None,
        })
    recent = []
    for turn in list(turns)[-12:]:
        content = turn.content
        if turn.role == "assistant":
            try:
                data = json.loads(content)
                if isinstance(data, dict):
                    content = data.get("summary", "Previous semantic edit proposal")
            except (ValueError, TypeError):
                pass
        recent.append({"role": turn.role, "content": CompiledAssistantContext._scrub_text(content)[:2000]})
    # 全量graph、asset bytes、path、provider credentialを渡さずbounded JSONにする。
    model = {"selected": selected, "recent_turns": recent}
    while len(json.dumps(model, ensure_ascii=False)) > 48_000 and recent:
        recent.pop(0)
    if len(json.dumps(model, ensure_ascii=False)) > 48_000:
        for node in selected:
            node["settings"] = {"detail": "Settings omitted by context budget"}
            node["instruction"] = node["instruction"][:500]
    return {"revision_id": revision.revision_id, "revision_checksum": revision.checksum, "selected_node_ids": list(selected_ids), "references": pins, "model": model}
