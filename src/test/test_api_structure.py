"""Smoke tests for the FastAPI task service structure."""

from api.main import app
from api.repository import ResearchTaskRepository


def test_repository_exposes_resume_claim() -> None:
    """The service must be able to claim waiting tasks."""

    assert callable(
        getattr(
            ResearchTaskRepository,
            "claim_for_resume",
            None,
        )
    )


def test_research_api_routes_are_registered() -> None:
    """All public task lifecycle routes are present."""

    route_paths = {
        route.path
        for route in app.routes
    }

    assert {
        "/health",
        "/research-tasks",
        "/research-tasks/{task_id}",
        "/research-tasks/{task_id}/resume",
        "/research-tasks/{task_id}/retry",
    }.issubset(route_paths)
