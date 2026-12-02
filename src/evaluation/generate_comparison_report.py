"""Generate a deduplicated comparison report from evaluation results."""

from __future__ import annotations

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import evaluate_hard_gates
from evaluation.schemas import EvaluationRecord


RESULTS_DIR = Path(__file__).parent / "results"

DEFAULT_VARIANT_FILES = {
    "linear": RESULTS_DIR / "linear_evaluation.jsonl",
    "multi_agent": (
        RESULTS_DIR / "multi_agent_evaluation_complete.jsonl"
    ),
    "reliable": RESULTS_DIR / "reliable_evaluation.jsonl",
}

DEFAULT_FAULT_FILE = RESULTS_DIR / "fault_injection_results.json"
DEFAULT_JSON_OUTPUT = RESULTS_DIR / "comparison_metrics.json"
DEFAULT_MARKDOWN_OUTPUT = RESULTS_DIR / "comparison_report.md"


def load_latest_records(
    path: Path,
    expected_variant: str,
) -> dict[str, EvaluationRecord]:
    """Load the last valid record for every case ID."""

    if not path.exists():
        raise FileNotFoundError(f"Evaluation result not found: {path}")

    latest: dict[str, EvaluationRecord] = {}

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            record = EvaluationRecord.model_validate_json(line)
        except Exception as exc:
            raise ValueError(
                f"Invalid evaluation record in {path} at "
                f"line {line_number}: {exc}"
            ) from exc

        if record.agent_variant != expected_variant:
            raise ValueError(
                f"Expected variant {expected_variant!r} in {path}, "
                f"found {record.agent_variant!r} at line {line_number}."
            )

        latest[record.case.id] = record

    return latest


def safe_average(total: float, count: int) -> float:
    return total / count if count else 0.0


def summarize_variant(
    records: dict[str, EvaluationRecord],
) -> dict[str, Any]:
    """Calculate aggregate deterministic metrics for one variant."""

    values = list(records.values())
    case_count = len(values)
    success_count = sum(
        record.objective.run_status.value == "success"
        for record in values
    )
    partial_count = sum(
        record.objective.run_status.value == "partial"
        for record in values
    )
    failed_count = sum(
        record.objective.run_status.value == "failed"
        for record in values
    )
    hard_gate_pass_count = sum(
        evaluate_hard_gates(record.objective).passed
        for record in values
    )

    totals = {
        "duration_seconds": sum(
            record.objective.duration_seconds for record in values
        ),
        "tokens": sum(
            record.trajectory.token_usage.total_tokens
            for record in values
        ),
        "model_calls": sum(
            record.trajectory.model_call_count for record in values
        ),
        "tool_calls": sum(
            record.trajectory.tool_call_count for record in values
        ),
        "node_executions": sum(
            record.trajectory.node_execution_count for record in values
        ),
        "retries": sum(
            record.trajectory.retry_count for record in values
        ),
        "sources": sum(
            record.objective.source_count for record in values
        ),
        "citations": sum(
            record.objective.citation_count for record in values
        ),
        "errors": sum(
            record.objective.error_count for record in values
        ),
    }

    averages = {
        name: safe_average(value, case_count)
        for name, value in totals.items()
    }

    return {
        "case_count": case_count,
        "success_count": success_count,
        "partial_count": partial_count,
        "failed_count": failed_count,
        "success_rate": safe_average(success_count, case_count),
        "hard_gate_pass_count": hard_gate_pass_count,
        "hard_gate_pass_rate": safe_average(
            hard_gate_pass_count,
            case_count,
        ),
        "totals": totals,
        "averages": averages,
    }


def load_fault_summary(path: Path) -> dict[str, Any]:
    """Load and aggregate the deterministic fault-injection run."""

    if not path.exists():
        raise FileNotFoundError(f"Fault result not found: {path}")

    report = json.loads(path.read_text(encoding="utf-8"))
    retry_results = report.get("retry_results", [])
    fallback_results = report.get("fallback_results", [])

    transient_ids = {
        "model_timeout_once",
        "tool_connection_error_once",
        "model_rate_limit_once",
    }
    permanent_ids = {
        "model_authentication_error",
        "tool_unknown_error",
    }

    reliable_recovery = [
        result
        for result in retry_results
        if result.get("scenario_id") in transient_ids
        and result.get("variant") == "reliable"
    ]
    baseline_transient = [
        result
        for result in retry_results
        if result.get("scenario_id") in transient_ids
        and result.get("variant") == "multi_agent"
    ]
    permanent_fail_fast = [
        result
        for result in retry_results
        if result.get("scenario_id") in permanent_ids
    ]

    return {
        "suite": report.get("suite"),
        "uses_external_api": report.get("uses_external_api"),
        "all_passed": report.get("all_passed", False),
        "transient_recovery": {
            "passed": sum(
                result.get("passed", False)
                and result.get("succeeded", False)
                for result in reliable_recovery
            ),
            "total": len(reliable_recovery),
        },
        "baseline_transient_failure": {
            "passed": sum(
                result.get("passed", False)
                and not result.get("succeeded", True)
                for result in baseline_transient
            ),
            "total": len(baseline_transient),
        },
        "permanent_fail_fast": {
            "passed": sum(
                result.get("passed", False)
                and result.get("attempts") == 1
                for result in permanent_fail_fast
            ),
            "total": len(permanent_fail_fast),
        },
        "fallback_preservation": {
            "passed": sum(
                result.get("passed", False)
                and result.get("fallback_generated", False)
                and result.get("evidence_preserved", False)
                for result in fallback_results
            ),
            "total": len(fallback_results),
        },
    }


def validate_case_sets(
    records_by_variant: dict[str, dict[str, EvaluationRecord]],
) -> list[str]:
    """Ensure every architecture was evaluated on the same cases."""

    case_sets = {
        variant: set(records)
        for variant, records in records_by_variant.items()
    }
    reference_variant = next(iter(case_sets))
    reference_cases = case_sets[reference_variant]

    for variant, case_ids in case_sets.items():
        if case_ids != reference_cases:
            missing = sorted(reference_cases - case_ids)
            extra = sorted(case_ids - reference_cases)
            raise ValueError(
                f"Case mismatch for {variant}: missing={missing}, "
                f"extra={extra}."
            )

    return sorted(reference_cases)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def number(value: float) -> str:
    return f"{value:,.2f}"


def relative_change(new_value: float, old_value: float) -> float:
    """Return proportional change while handling a zero baseline."""

    if old_value == 0:
        return 0.0

    return (new_value - old_value) / old_value


def display_path(path: Path) -> str:
    """Prefer a repository-relative path in generated artifacts."""

    source_root = Path(__file__).parents[1].resolve()

    try:
        return str(path.resolve().relative_to(source_root))
    except ValueError:
        return str(path)


def build_markdown(
    *,
    generated_at: str,
    summaries: dict[str, dict[str, Any]],
    records_by_variant: dict[str, dict[str, EvaluationRecord]],
    case_ids: list[str],
    fault_summary: dict[str, Any],
    source_files: dict[str, str],
) -> str:
    """Render a concise, README-ready Markdown report."""

    labels = {
        "linear": "Linear Baseline",
        "multi_agent": "Multi-Agent Baseline",
        "reliable": "Reliable Agent",
    }
    lines = [
        "# Agent Architecture Evaluation Report",
        "",
        f"Generated at: `{generated_at}`",
        "",
        "## Method",
        "",
        "All three variants used the same 15-case dataset, model provider, "
        "search configuration, 360-second per-case budget, and deterministic "
        "metric implementation. When a JSONL file contained repeated runs, "
        "only the last valid record for each case ID was used.",
        "",
        "The normal evaluation measures execution outcomes and cost proxies; "
        "it does not by itself prove factual correctness or report quality.",
        "",
        "## Aggregate comparison",
        "",
        "| Variant | Success | Hard gates | Avg time (s) | Avg tokens | "
        "Avg model calls | Avg tool calls | Avg sources | Avg citations | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for variant in ("linear", "multi_agent", "reliable"):
        summary = summaries[variant]
        avg = summary["averages"]
        lines.append(
            f"| {labels[variant]} | "
            f"{summary['success_count']}/{summary['case_count']} "
            f"({pct(summary['success_rate'])}) | "
            f"{summary['hard_gate_pass_count']}/{summary['case_count']} | "
            f"{number(avg['duration_seconds'])} | "
            f"{number(avg['tokens'])} | "
            f"{number(avg['model_calls'])} | "
            f"{number(avg['tool_calls'])} | "
            f"{number(avg['sources'])} | "
            f"{number(avg['citations'])} | "
            f"{summary['totals']['errors']} |"
        )

    linear_avg = summaries["linear"]["averages"]
    multi_avg = summaries["multi_agent"]["averages"]
    reliable_avg = summaries["reliable"]["averages"]
    success_point_change = (
        summaries["reliable"]["success_rate"]
        - summaries["multi_agent"]["success_rate"]
    ) * 100
    lines.extend(
        [
            "",
            "### Cost and reliability deltas",
            "",
            f"- Multi-Agent vs Linear: average time increased by "
            f"{pct(relative_change(multi_avg['duration_seconds'], linear_avg['duration_seconds']))} "
            f"and average tokens increased by "
            f"{pct(relative_change(multi_avg['tokens'], linear_avg['tokens']))}.",
            f"- Reliable vs Multi-Agent: success rate "
            f"+{success_point_change:.1f} percentage points, average time changed by "
            f"{pct(relative_change(reliable_avg['duration_seconds'], multi_avg['duration_seconds']))}, "
            f"and average tokens changed by "
            f"{pct(relative_change(reliable_avg['tokens'], multi_avg['tokens']))}.",
            "- Citation count is a syntactic count of markers such as `[1]`; "
            "it does not establish citation correctness or claim support.",
        ]
    )

    lines.extend(
        [
            "",
            "## Per-case status",
            "",
            "| Case | Linear | Multi-Agent | Reliable |",
            "|---|---|---|---|",
        ]
    )

    for case_id in case_ids:
        statuses = {
            variant: records_by_variant[variant][
                case_id
            ].objective.run_status.value
            for variant in records_by_variant
        }
        lines.append(
            f"| `{case_id}` | {statuses['linear']} | "
            f"{statuses['multi_agent']} | {statuses['reliable']} |"
        )

    recovery = fault_summary["transient_recovery"]
    baseline_failure = fault_summary["baseline_transient_failure"]
    fail_fast = fault_summary["permanent_fail_fast"]
    fallback = fault_summary["fallback_preservation"]
    lines.extend(
        [
            "",
            "## Deterministic reliability validation",
            "",
            "The fault-injection suite used fake operations and did not call "
            "an external model or search service.",
            "",
            "| Reliability behavior | Passed |",
            "|---|---:|",
            f"| Reliable recovery from transient failures | "
            f"{recovery['passed']}/{recovery['total']} |",
            f"| No-retry baseline stops on transient failures | "
            f"{baseline_failure['passed']}/{baseline_failure['total']} |",
            f"| Permanent errors fail fast without retry | "
            f"{fail_fast['passed']}/{fail_fast['total']} |",
            f"| Compression/report fallback preserves evidence | "
            f"{fallback['passed']}/{fallback['total']} |",
            "",
            "## Interpretation",
            "",
            "- The Reliable Agent completed all 15 normal cases in its latest "
            "run, while the no-retry Multi-Agent baseline completed 13.",
            "- The Reliable Agent normal run recorded zero retries, so the "
            "normal-run difference alone cannot be attributed causally to "
            "retry logic.",
            "- The deterministic fault-injection suite separately verifies "
            "that retryable failures recover under the Reliable policy, while "
            "authentication and unknown-tool errors stop immediately.",
            "- A successful Linear run does not establish equal answer quality. "
            "The current report intentionally excludes subjective semantic "
            "quality scoring.",
            "",
            "## Source files",
            "",
        ]
    )

    for name, path in source_files.items():
        lines.append(f"- `{name}`: `{path}`")

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deduplicated architecture comparison reports."
    )
    parser.add_argument(
        "--linear",
        type=Path,
        default=DEFAULT_VARIANT_FILES["linear"],
    )
    parser.add_argument(
        "--multi-agent",
        type=Path,
        default=DEFAULT_VARIANT_FILES["multi_agent"],
    )
    parser.add_argument(
        "--reliable",
        type=Path,
        default=DEFAULT_VARIANT_FILES["reliable"],
    )
    parser.add_argument(
        "--fault-results",
        type=Path,
        default=DEFAULT_FAULT_FILE,
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=DEFAULT_JSON_OUTPUT,
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=DEFAULT_MARKDOWN_OUTPUT,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variant_files = {
        "linear": args.linear,
        "multi_agent": args.multi_agent,
        "reliable": args.reliable,
    }
    records_by_variant = {
        variant: load_latest_records(path, variant)
        for variant, path in variant_files.items()
    }
    case_ids = validate_case_sets(records_by_variant)
    summaries = {
        variant: summarize_variant(records)
        for variant, records in records_by_variant.items()
    }
    fault_summary = load_fault_summary(args.fault_results)
    generated_at = datetime.now(timezone.utc).isoformat()
    source_files = {
        **{
            variant: display_path(path)
            for variant, path in variant_files.items()
        },
        "fault_injection": display_path(args.fault_results),
    }
    payload = {
        "generated_at": generated_at,
        "case_ids": case_ids,
        "variants": summaries,
        "fault_injection": fault_summary,
        "source_files": source_files,
    }

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.markdown_output.write_text(
        build_markdown(
            generated_at=generated_at,
            summaries=summaries,
            records_by_variant=records_by_variant,
            case_ids=case_ids,
            fault_summary=fault_summary,
            source_files=source_files,
        ),
        encoding="utf-8",
    )

    print("Comparison report generated.")
    print(f"JSON: {args.json_output}")
    print(f"Markdown: {args.markdown_output}")


if __name__ == "__main__":
    main()
