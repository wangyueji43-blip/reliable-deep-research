"""Generate a deduplicated comparison report from evaluation results."""

from __future__ import annotations

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.metrics import calculate_objective_metrics, evaluate_hard_gates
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

        # Reconstruct missing metrics for older JSONL records.
        if not {"invalid_citation_count", "citation_check_failed"}.issubset(
            record.objective.model_fields_set
        ):
            record.objective = calculate_objective_metrics(
                record.objective.run_status, record.final_report, record.sources,
                record.errors, record.objective.duration_seconds,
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
    if not case_sets or not all(case_sets.values()):
        raise ValueError("No completed evaluation records for at least one variant.")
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

        for case_id in case_ids:
            reference = records_by_variant[reference_variant][case_id]
            current = records_by_variant[variant][case_id]
            if reference.case != current.case or reference.agent_model != current.agent_model:
                raise ValueError(f"Question or model mismatch for {variant}/{case_id}")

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
        "adaptive": "Adaptive Agent",
    }
    lines = [
        "# Agent Architecture Evaluation Report",
        "",
        f"Generated at: `{generated_at}`",
        "",
        "## Method",
        "",
        f"Compared {len(summaries)} workflows on {len(case_ids)} matched questions. "
        "Each row uses the last record per question in the supplied file.",
        "",
        "Token counts measure usage. Citation checks cover numbering, presence and recorded evidence-check errors. "
        "Factual accuracy and coverage need separate review.",
        "",
        "## Aggregate comparison",
        "",
        "| Variant | Success | Hard gates | Avg time (s) | Avg tokens | "
        "Avg model calls | Avg tool calls | Avg sources | Avg citations | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for variant in summaries:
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

    lines.extend([
        "", "## Paired runs", "",
        "| Case | Workflow | Observed route | Status | Seconds | Tokens | Cited / collected |",
        "|---|---|---|---|---:|---:|---:|",
    ])
    for case_id in case_ids:
        for variant, records in records_by_variant.items():
            record = records[case_id]
            metrics = record.objective
            route = " → ".join(
                event.name for event in record.trace_events
                if event.event_type == "node" and event.name in {"search", "research_supervisor"}
            )
            lines.append(
                f"| {case_id} | {labels[variant]} | {route or 'unknown'} | "
                f"{metrics.run_status.value} | {metrics.duration_seconds:.2f} | "
                f"{record.trajectory.token_usage.total_tokens} | "
                f"{metrics.cited_source_count}/{metrics.source_count} |"
            )

    if "adaptive" in summaries and "reliable" in summaries:
        lines.extend(["", "## Adaptive change relative to the reliable workflow", ""])
        for metric in ("tokens", "duration_seconds"):
            baseline = summaries["reliable"]["totals"][metric]
            if baseline:
                delta = relative_change(summaries["adaptive"]["totals"][metric], baseline)
                lines.append(f"- {metric} {delta:+.1%}")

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
    parser.add_argument("--adaptive", type=Path, help="Include adaptive routing results.")
    parser.add_argument("--skip-multi-agent", action="store_true",
                        help="Omit the additional no-retry baseline.")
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
    if args.skip_multi_agent:
        del variant_files["multi_agent"]
    if args.adaptive:
        variant_files["adaptive"] = args.adaptive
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
