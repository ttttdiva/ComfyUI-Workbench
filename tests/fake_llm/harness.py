"""In-memory Studio-side harness around the Fake LLM provider adapter."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Mapping

from .adapter import HttpFakeLlmProviderAdapter
from .server import FORBIDDEN_KEYS, PROVIDERS, _contains_forbidden

ALLOWED_DIFF_FIELDS = {"named_input", "reference_binding", "stage", "variation", "strength", "denoise", "seed"}


def _now() -> str: return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
def _hash(value: Any) -> str: return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class AssistantHarness:
    def __init__(self, adapter: HttpFakeLlmProviderAdapter, *, workspace_id: str = "wsp_aaaaaaaaaaaa", project_id: str = "prj_aaaaaaaaaaaa", principal_id: str = "prn_aaaaaaaaaaaa") -> None:
        self.adapter = adapter
        self.workspace_id, self.project_id, self.principal_id = workspace_id, project_id, principal_id
        self.jobs: dict[str, dict[str, Any]] = {}
        self.drafts: dict[str, dict[str, Any]] = {}
        self.revisions: dict[str, dict[str, Any]] = {}
        self.history_by_draft: dict[str, list[str]] = {}
        self.proposals: dict[str, dict[str, Any]] = {}
        self.runs: dict[str, dict[str, Any]] = {}
        self._counters: dict[str, int] = {}
        self._idempotency: dict[tuple[str, str], str] = {}
        self._idempotency_digest: dict[tuple[str, str], str] = {}

    def _id(self, prefix: str) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}_{self._counters[prefix]:012d}"

    def _scope(self, request: Mapping[str, Any]) -> None:
        if request.get("workspace_id") != self.workspace_id or request.get("project_id") != self.project_id:
            raise PermissionError("cross-scope assistant request")
        consent = request.get("consent")
        if not isinstance(consent, Mapping) or consent.get("approved") is not True:
            raise PermissionError("explicit assistant consent is required")
        if _contains_forbidden(request):
            raise ValueError("forbidden raw/path/secret value")

    async def generate(self, request: Mapping[str, Any]) -> dict[str, Any]:
        self._scope(request)
        key = ("generate", str(request["idempotency_key"]))
        digest = _hash({name: request[name] for name in request if name not in {"fake_scenario", "delay_seconds", "timeout_seconds"}})
        existing = self._idempotency.get(key)
        if existing:
            if self._idempotency_digest.get(key) != digest:
                raise ValueError("idempotency key payload conflict")
            return copy.deepcopy(self.drafts[existing])
        provider_id, model_id = str(request["provider_id"]), str(request["model_id"])
        capabilities = PROVIDERS.get(provider_id, {}).get(model_id)
        if capabilities is None or any(cap not in capabilities for cap in request["required_capabilities"]):
            raise ValueError("unknown provider/model capability")
        submitted = await self.adapter.submit(request)
        job_id = self._id("pgj")
        input_checksum = _hash({key: request[key] for key in request if key not in {"fake_scenario", "delay_seconds"}})
        now = _now()
        self.jobs[job_id] = {
            "prompt_generation_job_id": job_id, "workspace_id": self.workspace_id, "project_id": self.project_id,
            "provider_id": provider_id, "model_id": model_id, "media": request["media"], "purpose": request["purpose"], "status": "running",
            "attempt": 1, "max_attempts": 3, "recovery_count": 0, "cancel_requested": False,
            "version_refs": copy.deepcopy(request["version_refs"]), "input_checksum": input_checksum,
            "idempotency_key": request["idempotency_key"], "prompt_draft_id": None, "error": None,
            "created_at": now, "updated_at": now, "provider_generation_id": submitted["generation_id"],
        }
        content = await self.adapter.wait(submitted["generation_id"], timeout_seconds=float(request.get("timeout_seconds", 1.0)))
        draft_id = self._id("pdr")
        refs = request["version_refs"]
        draft = {
            "prompt_draft_id": draft_id, "prompt_generation_job_id": job_id, "workspace_id": self.workspace_id, "project_id": self.project_id,
            "media": request["media"], "provider_id": provider_id, "model_id": model_id, "status": "validated", "content": content,
            "context_refs": copy.deepcopy(request.get("context_refs", [])), "system_instruction": copy.deepcopy(refs["system_instruction"]),
            "few_shot_set": copy.deepcopy(refs["few_shot_set"]), "output_format": copy.deepcopy(refs["output_format"]),
            "input_checksum": input_checksum, "output_checksum": _hash(content), "current_revision_id": None,
            "created_at": now, "updated_at": now,
        }
        self.drafts[draft_id] = draft
        self.history_by_draft[draft_id] = []
        self.jobs[job_id].update(status="succeeded", prompt_draft_id=draft_id, updated_at=_now())
        self._idempotency[key] = draft_id
        self._idempotency_digest[key] = digest
        return copy.deepcopy(draft)

    def preview(self, content: Mapping[str, Any]) -> dict[str, Any]:
        """Render edited fields deterministically without provider, persistence, or Run."""
        if _contains_forbidden(content) or set(content) != {"kind", "subject", "scene", "style", "composition", "lighting", "negative_constraints", "reference_bindings"}:
            return {"workspace_id": self.workspace_id, "project_id": self.project_id, "status": "invalid", "content": copy.deepcopy(content), "rendered_preview": "", "input_checksum": _hash(content), "output_checksum": _hash(""), "validation_errors": ["typed image fields are required"]}
        rendered = ". ".join(str(content[key]) for key in ("subject", "scene", "style", "composition", "lighting"))
        if content["negative_constraints"]:
            rendered += ". Avoid: " + ", ".join(content["negative_constraints"])
        return {"workspace_id": self.workspace_id, "project_id": self.project_id, "status": "ready", "content": copy.deepcopy(content), "rendered_preview": rendered, "input_checksum": _hash(content), "output_checksum": _hash(rendered), "validation_errors": []}

    def revise(self, draft_id: str, content: Mapping[str, Any], *, idempotency_key: str) -> dict[str, Any]:
        draft = self.drafts[draft_id]
        key = ("revise", idempotency_key)
        existing = self._idempotency.get(key)
        if existing:
            return copy.deepcopy(self.revisions[existing])
        if _contains_forbidden(content) or set(content) != {"kind", "subject", "scene", "style", "composition", "lighting", "negative_constraints", "reference_bindings"}:
            raise ValueError("revision content is not a typed PromptDraft")
        parent = draft.get("current_revision_id")
        revision_id = self._id("prv")
        revision = {
            "prompt_revision_id": revision_id, "prompt_draft_id": draft_id, "workspace_id": self.workspace_id, "project_id": self.project_id,
            "revision": len(self.history_by_draft[draft_id]) + 1, "immutable": True, "source": "edited", "parent_revision_id": parent,
            "reuse_source_revision_id": None, "provider_id": draft["provider_id"], "model_id": draft["model_id"], "content": copy.deepcopy(content),
            "context_refs": copy.deepcopy(draft["context_refs"]), "system_instruction": copy.deepcopy(draft["system_instruction"]),
            "few_shot_set": copy.deepcopy(draft["few_shot_set"]), "output_format": copy.deepcopy(draft["output_format"]),
            "input_checksum": draft["input_checksum"], "output_checksum": _hash(content), "created_at": _now(),
        }
        self.revisions[revision_id] = revision
        self.history_by_draft[draft_id].append(revision_id)
        draft.update(content=copy.deepcopy(content), output_checksum=revision["output_checksum"], current_revision_id=revision_id, status="edited", updated_at=_now())
        self._idempotency[key] = revision_id
        return copy.deepcopy(revision)

    def history(self, draft_id: str) -> list[dict[str, Any]]:
        return [copy.deepcopy(self.revisions[value]) for value in self.history_by_draft[draft_id]]

    def reuse(self, revision_id: str, *, provider_id: str, model_id: str, idempotency_key: str) -> dict[str, Any]:
        source = self.revisions[revision_id]
        if model_id not in PROVIDERS.get(provider_id, {}):
            raise ValueError("provider/model is not allowlisted")
        key = ("reuse", idempotency_key)
        existing = self._idempotency.get(key)
        if existing:
            return copy.deepcopy(self.revisions[existing])
        new_id = self._id("prv")
        reused = copy.deepcopy(source)
        reused.update(prompt_revision_id=new_id, revision=source["revision"] + 1, source="reused", parent_revision_id=revision_id,
                      reuse_source_revision_id=revision_id, provider_id=provider_id, model_id=model_id, created_at=_now())
        self.revisions[new_id] = reused
        self.history_by_draft[source["prompt_draft_id"]].append(new_id)
        self._idempotency[key] = new_id
        return copy.deepcopy(reused)

    def propose(self, revision_id: str, semantic_diff: list[Mapping[str, Any]], *, idempotency_key: str) -> dict[str, Any]:
        revision = self.revisions[revision_id]
        if not semantic_diff or any(set(item) != {"field", "name", "before", "after"} or item["field"] not in ALLOWED_DIFF_FIELDS for item in semantic_diff):
            raise ValueError("proposal contains a non-semantic or unknown diff field")
        key = ("propose", idempotency_key)
        existing = self._idempotency.get(key)
        if existing:
            return copy.deepcopy(self.proposals[existing])
        proposal_id = self._id("wfp")
        now = _now()
        context_refs = copy.deepcopy(revision["context_refs"])
        body = {
            "prompt_draft_id": revision["prompt_draft_id"], "prompt_revision_id": revision_id,
            "parent_prompt_revision_id": revision.get("parent_revision_id"),
            "context_refs": context_refs, "context_checksum": _hash(context_refs),
            "workflow_selector_id": "wsl_aaaaaaaaaaaa", "operation": "generate", "semantic_diff": semantic_diff,
        }
        proposal = {
            "workflow_proposal_id": proposal_id, "workspace_id": self.workspace_id, "project_id": self.project_id, **copy.deepcopy(body),
            "status": "validated", "proposal_checksum": _hash(body), "confirmed_by": None, "confirmed_at": None,
            "rejection_reason": None, "compose_plan_id": None, "batch_id": None, "run_ids": [], "created_at": now, "updated_at": now,
        }
        self.proposals[proposal_id] = proposal
        self._idempotency[key] = proposal_id
        return copy.deepcopy(proposal)

    def confirm(self, proposal_id: str, *, proposal_checksum: str, idempotency_key: str) -> dict[str, Any]:
        proposal = self.proposals[proposal_id]
        if proposal_checksum != proposal["proposal_checksum"]:
            raise ValueError("proposal checksum changed")
        key = ("confirm", idempotency_key)
        existing = self._idempotency.get(key)
        if existing and existing != proposal_id:
            raise ValueError("idempotency key conflict")
        if proposal["status"] == "rejected":
            raise ValueError("rejected proposal cannot be confirmed")
        proposal.update(status="confirmed", confirmed_by=self.principal_id, confirmed_at=proposal["confirmed_at"] or _now(), updated_at=_now())
        self._idempotency[key] = proposal_id
        return copy.deepcopy(proposal)

    def reject(self, proposal_id: str, *, reason: str) -> dict[str, Any]:
        proposal = self.proposals[proposal_id]
        if proposal["status"] == "applied": raise ValueError("applied proposal cannot be rejected")
        proposal.update(status="rejected", rejection_reason=reason, updated_at=_now())
        return copy.deepcopy(proposal)

    def apply(self, proposal_id: str, *, idempotency_key: str) -> dict[str, Any]:
        proposal = self.proposals[proposal_id]
        if proposal["status"] not in {"confirmed", "applied"}:
            raise PermissionError("explicit confirmation is required before Run creation")
        key = ("apply", idempotency_key)
        existing = self._idempotency.get(key)
        if existing:
            return copy.deepcopy(proposal)
        run_id, compose_id, batch_id = self._id("run"), self._id("cmp"), self._id("bat")
        self.runs[run_id] = {"run_id": run_id, "proposal_id": proposal_id, "status": "queued"}
        proposal.update(status="applied", compose_plan_id=compose_id, batch_id=batch_id, run_ids=[run_id], updated_at=_now())
        self._idempotency[key] = proposal_id
        return copy.deepcopy(proposal)
