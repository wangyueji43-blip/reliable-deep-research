"""CLI for structural and blind pairwise report-quality evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import os

from pathlib import Path
from typing import Any

from evaluation.generate_comparison_report import (
    DEFAULT_VARIANT_FILES,
    load_latest_records,
    validate_case_sets,
)
from evaluation.report_quality import (
    COMPARISONS,
    DEFAULT_DETERMINISTIC_OUTPUT,
    DEFAULT_PAIRWISE_OUTPUT,
    DEFAULT_REPORT_OUTPUT,
    aggregate_deterministic_metrics,
    build_judge_model,
    deterministic_report_metrics,
    judge_pair,
    load_completed_pairs,
    pair_key,
    summarize_pairwise,
    utc_now,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved reports without rerunning research agents."
        )
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Run blind pairwise LLM judging after offline metrics.",
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Optional judge model; defaults to LLM_MODEL.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=300.0,
        help=(
            "Maximum time for one judge request. This prevents a stalled "
            "provider connection from blocking the entire evaluation."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Retries after a failed judge request; defaults to no retry.",
    )
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=None,
        help=(
            "Evaluate at most this many unfinished pairs in this run. "
            "Completed pairs are always reused."
        ),
    )
    parser.add_argument(
        "--deterministic-output",
        type=Path,
        default=DEFAULT_DETERMINISTIC_OUTPUT,
    )
    parser.add_argument(
        "--pairwise-output",
        type=Path,
        default=DEFAULT_PAIRWISE_OUTPUT,
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=DEFAULT_REPORT_OUTPUT,
    )
    return parser.parse_args()


def load_variant_records():
    records = {
        variant: load_latest_records(path, variant)
        for variant, path in DEFAULT_VARIANT_FILES.items()
    }
    case_ids = validate_case_sets(records)
    return records, case_ids


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def render_markdown(
    deterministic_summary: dict[str, Any],
    pairwise_summary: dict[str, Any] | None,
) -> str:
    lines = [
        "# Report Quality Comparison",
        "",
        f"Generated at: `{utc_now()}`",
        "",
        "## Deterministic report structure",
        "",
        "These metrics check citation syntax and report structure. They do "
        "not prove factual correctness or semantic completeness.",
        "",
        "| Variant | Reports | Avg chars | Avg sources | Avg citations | "
        "Invalid citations | Cited-source coverage | Cited-text-unit ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in ("linear", "multi_agent", "reliable"):
        item = deterministic_summary[variant]
        avg = item["averages"]
        lines.append(
            f"| {variant} | {item['reports_generated']}/{item['case_count']} | "
            f"{avg['report_char_count']:.1f} | {avg['source_count']:.2f} | "
            f"{avg['citation_count']:.2f} | "
            f"{avg['invalid_citation_count']:.2f} | "
            f"{avg['cited_source_coverage'] * 100:.1f}% | "
            f"{avg['cited_text_unit_ratio'] * 100:.1f}% |"
        )

    lines.extend(["", "## Blind pairwise judge", ""])
    if pairwise_summary is None:
        lines.append(
            "Not run. Execute `python -m evaluation.run_report_quality "
            "--judge` to evaluate saved reports without rerunning agents."
        )
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| Comparison | Judged | Left wins | Right wins | Ties | Failed |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for name, item in pairwise_summary["comparisons"].items():
        left, _, right = name.partition("_vs_")
        lines.append(
            f"| {left} vs {right} | {item['judged']}/{item['total']} | "
            f"{item['wins'].get(left, 0)} | {item['wins'].get(right, 0)} | "
            f"{item['wins'].get('tie', 0)} | {item['judge_failed']} |"
        )

    lines.extend(
        [
            "",
            "### Average rubric scores",
            "",
            "| Variant | Completeness | Groundedness | Citation | Source quality | "
            "Analysis depth | Clarity |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for variant, scores in pairwise_summary["average_scores"].items():
        lines.append(
            f"| {variant} | {scores['completeness']:.2f} | "
            f"{scores['groundedness']:.2f} | "
            f"{scores['citation_correctness']:.2f} | "
            f"{scores['source_quality']:.2f} | "
            f"{scores['analysis_depth']:.2f} | "
            f"{scores['clarity_and_concision']:.2f} |"
        )

    lines.extend(
        [
            "",
            "The reports were anonymized as A/B and their order was "
            "deterministically varied. Pairwise LLM judging remains a model-based "
            "estimate and should not be presented as ground-truth accuracy.",
        ]
    )
    return "\n".join(lines) + "\n"


async def async_main(args: argparse.Namespace) -> None:
    records_by_variant, case_ids = load_variant_records()
    deterministic_items = [
        deterministic_report_metrics(record)
        for records in records_by_variant.values()
        for record in records.values()
    ]
    deterministic_summary = aggregate_deterministic_metrics(
        deterministic_items
    )
    write_json(
        args.deterministic_output,
        {
            "generated_at": utc_now(),
            "summary": deterministic_summary,
            "records": deterministic_items,
        },
    )

    pairwise_summary = None
    if args.judge:
        completed = load_completed_pairs(args.pairwise_output)
        model = build_judge_model(args.judge_model)
        model_name = args.judge_model or os.getenv("LLM_MODEL") or "unknown"
        args.pairwise_output.parent.mkdir(parents=True, exist_ok=True)
        processed_pairs = 0
        limit_reached = False

        with args.pairwise_output.open("a", encoding="utf-8") as output:
            for left_variant, right_variant in COMPARISONS:
                for case_id in case_ids:
                    key = pair_key(case_id, left_variant, right_variant)
                    if key in completed and completed[key].get("mode") != "judge_failed":
                        print(f"Reusing pair: {key}", flush=True)
                        continue
                    if (
                        args.limit_pairs is not None
                        and processed_pairs >= args.limit_pairs
                    ):
                        limit_reached = True
                        break

                    print(f"Judging pair: {key}", flush=True)
                    case_records = {
                        variant: records_by_variant[variant][case_id]
                        for variant in (left_variant, right_variant)
                    }
                    result = await judge_pair(
                        case_id=case_id,
                        left_variant=left_variant,
                        right_variant=right_variant,
                        records=case_records,
                        model=model,
                        model_name=model_name,
                        timeout_seconds=args.timeout_seconds,
                        max_retries=args.max_retries,
                    )
                    output.write(json.dumps(result, ensure_ascii=False) + "\n")
                    output.flush()
                    completed[key] = result
                    processed_pairs += 1

                if limit_reached:
                    break

        pairwise_summary = summarize_pairwise(completed)
        write_json(
            args.pairwise_output.with_suffix(".summary.json"),
            {
                "generated_at": utc_now(),
                **pairwise_summary,
            },
        )
    elif args.pairwise_output.exists():
        completed = load_completed_pairs(args.pairwise_output)
        if completed:
            pairwise_summary = summarize_pairwise(completed)

    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        render_markdown(deterministic_summary, pairwise_summary),
        encoding="utf-8",
    )
    print(f"Deterministic metrics: {args.deterministic_output}")
    print(f"Quality report: {args.report_output}")
    if args.judge:
        print(f"Pairwise results: {args.pairwise_output}")


def main() -> None:
    asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    main()
