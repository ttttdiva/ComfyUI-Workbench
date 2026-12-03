"""Runtime route parity gate.

This test intentionally fails while the backend has not mounted the video
router.  Once the VideoStore/API worker lands, it becomes the evidence that
the OpenAPI route graph is also reachable from the FastAPI application.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from apps.api.main import create_app
from packages.contracts.validate import _collect_effective_route_methods


VIDEO_ROUTES = {
    "/api/v1/video/capabilities": {"GET"},
    "/api/v1/video/profiles": {"GET"},
    "/api/v1/video/plans/natural": {"POST"},
    "/api/v1/video/plans/manual": {"POST"},
    "/api/v1/video/plans/{video_plan_id}": {"GET"},
    "/api/v1/video/plans/{video_plan_id}/reuse": {"POST"},
    "/api/v1/video/plans/{video_plan_id}/preview": {"POST"},
    "/api/v1/video/previews/{video_preview_id}/apply": {"POST"},
    "/api/v1/video/applications/{video_application_id}/run": {"POST"},
    "/api/v1/video/jobs": {"GET"},
    "/api/v1/video/jobs/{video_job_id}": {"GET"},
    "/api/v1/video/jobs/{video_job_id}/cancel": {"POST"},
    "/api/v1/video/jobs/{video_job_id}/retry": {"POST"},
    "/api/v1/video/history": {"GET"},
}

IDENTITY_STRATEGY_ROUTES = {
    "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/strategy-profiles": {"GET", "POST"},
    "/api/v1/identity-strategy-profiles/{strategy_profile_id}": {"GET"},
    "/api/v1/identity-strategy-profiles/{strategy_profile_id}/verify": {"POST"},
    "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish": {"POST"},
}


def test_fastapi_mounts_every_canonical_video_route() -> None:
    app = create_app()
    actual = _collect_effective_route_methods(app.routes)
    missing = {
        path: sorted(methods - actual.get(path, set()))
        for path, methods in VIDEO_ROUTES.items()
        if not methods <= actual.get(path, set())
    }
    assert not missing, f"Video backend routes are not mounted yet: {missing}"


def test_video_routes_are_not_reachable_from_an_undeclared_non_api_prefix() -> None:
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/video/capabilities")
    assert response.status_code in {404, 405}


def test_fastapi_mounts_every_identity_strategy_route() -> None:
    """Route parity must include strategy calibration/publish, not only packs."""

    app = create_app()
    actual = _collect_effective_route_methods(app.routes)
    missing = {
        path: sorted(methods - actual.get(path, set()))
        for path, methods in IDENTITY_STRATEGY_ROUTES.items()
        if not methods <= actual.get(path, set())
    }
    assert not missing, f"Identity strategy backend routes are not mounted yet: {missing}"
