"""LangSmith helpers for API and task trace propagation."""

import logging

from langsmith.run_helpers import (
    get_current_run_tree,
)


def get_current_trace_headers(
) -> dict[str, str] | None:
    """Serialize the active trace for another execution boundary."""

    try:
        current_run = get_current_run_tree()
        return current_run.to_headers() if current_run is not None else None
    except Exception:
        logging.getLogger(__name__).warning("Trace propagation unavailable")
        return None
