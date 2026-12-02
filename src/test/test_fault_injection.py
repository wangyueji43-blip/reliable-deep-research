"""Offline verification of the fault-injection evaluation suite."""

import pytest

from evaluation.fault_injection import run_fault_injection_suite


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_fault_injection_suite_passes_without_external_api():
    report = await run_fault_injection_suite()

    assert report["uses_external_api"] is False
    assert report["all_passed"] is True
    assert len(report["retry_results"]) == 10
    assert len(report["fallback_results"]) == 2
