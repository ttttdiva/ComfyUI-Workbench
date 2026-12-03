from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.sequence_routes import create_sequence_router
from generation_studio.sequence import SequenceConflict, SequenceError


class ErrorService:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def for_scope(self, _scope):
        return self

    def generate_item(self, *_args, **_kwargs):
        raise self.error


def _client(error: Exception) -> TestClient:
    app = FastAPI()
    app.include_router(create_sequence_router(ErrorService(error)))
    return TestClient(app)


def test_sequence_conflict_is_projected_as_typed_409():
    response = _client(SequenceConflict("sequence operation key was reused with different content")).post(
        "/api/v1/sequences/seq_test/items/sqi_test/generate",
        json={"operation_idempotency_key": "operation-001"},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "idempotency_conflict"


def test_sequence_model_unavailable_is_projected_as_retryable_503():
    error = SequenceError("Start ComfyUI")
    error.code = "comfy_unavailable"
    error.action = "start_comfyui"
    error.retryable = True
    response = _client(error).post(
        "/api/v1/sequences/seq_test/items/sqi_test/generate",
        json={"operation_idempotency_key": "operation-002"},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == {"code": "comfy_unavailable", "message": "Start ComfyUI", "action": "start_comfyui", "retryable": True}
