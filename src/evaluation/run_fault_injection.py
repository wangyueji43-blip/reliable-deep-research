"""CLI for deterministic, offline fault-injection evaluation."""

import argparse
import asyncio
import json
from pathlib import Path

from evaluation.fault_injection import run_fault_injection_suite


DEFAULT_OUTPUT = (
    Path(__file__).parent
    / "results"
    / "fault_injection_results.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run deterministic failure scenarios without calling "
            "external models or tools."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    return parser.parse_args()


def print_results(report: dict) -> None:
    print("\nRetry and fail-fast scenarios")
    print("=" * 78)
    for result in report["retry_results"]:
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{status}] {result['scenario_id']} | "
            f"{result['variant']} | attempts={result['attempts']} | "
            f"succeeded={result['succeeded']} | "
            f"errors={result['error_kinds']}"
        )

    print("\nFallback scenarios")
    print("=" * 78)
    for result in report["fallback_results"]:
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[{status}] {result['scenario_id']} | "
            f"status={result['run_status']} | "
            f"fallback={result['fallback_generated']} | "
            f"evidence_preserved={result['evidence_preserved']}"
        )

    print("\nOverall:", "PASS" if report["all_passed"] else "FAIL")


async def async_main(args: argparse.Namespace) -> None:
    report = await run_fault_injection_suite()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print_results(report)
    if not report["all_passed"]:
        raise SystemExit(1)
    print(f"\nSaved results to: {args.output}")


def main() -> None:
    asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    main()
