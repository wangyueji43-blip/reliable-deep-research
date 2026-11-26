"""Create a small editable human-review JSONL file."""

import argparse
import json

from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.results.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lines = []

    for record in records:
        lines.append(
            json.dumps(
                {
                    "case_id": record["case"]["id"],
                    "question": record["case"]["question"],
                    "final_report": record.get(
                        "final_report"
                    ),
                    "reviewer_id": "fill-me",
                    "passed_hard_gates": None,
                    "completeness": None,
                    "groundedness": None,
                    "citation_correctness": None,
                    "coherence": None,
                    "instruction_following": None,
                    "critical_issues": [],
                    "notes": "",
                },
                ensure_ascii=False,
            )
        )

    args.output.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(
        f"Created {len(lines)} human-review entries: "
        f"{args.output}"
    )


if __name__ == "__main__":
    main()
