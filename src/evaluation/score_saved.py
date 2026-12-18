"""Score matched saved reports, resuming completed ratings without rerunning search."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from evaluation.generate_comparison_report import load_latest_records, validate_case_sets
from evaluation.judge import build_judge_prompt, evaluate_with_judge
from reliable_research.model import get_chat_model


async def score(directory: Path, output: Path, prefix: str):
    records = {
        variant: load_latest_records(directory / f"{prefix}{variant}.jsonl", variant)
        for variant in ("linear", "reliable", "adaptive")
    }
    cases = validate_case_sets(records)
    ratings = json.loads(output.read_text(encoding="utf8")) if output.exists() else {}
    model = get_chat_model().model_name
    limit = asyncio.Semaphore(2)

    async def rate(variant, case):
        record = records[variant][case]
        key = f"{variant}/{case}"
        digest = hashlib.sha256((model + build_judge_prompt(record)).encode()).hexdigest()
        if ratings.get(key, {}).get("digest") == digest:
            return True
        async with limit:
            rating = await evaluate_with_judge(record, timeout_seconds=100)
            if rating is None:
                print(key, "unscored", flush=True)
                return False
            ratings[key] = {"digest": digest, "rating": rating.model_dump(mode="json")}
            temp = output.with_suffix(".tmp")
            temp.write_text(json.dumps(ratings, ensure_ascii=False, indent=2), encoding="utf8")
            temp.replace(output)
            print(key, "scored", flush=True)
            return True

    completed = await asyncio.gather(*(rate(v, case) for case in cases for v in records))
    if not all(completed):
        raise SystemExit("Partial results saved. Run again to retry missing scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", default="route_v1_")
    args = parser.parse_args()
    asyncio.run(score(args.directory, args.directory / f"{args.prefix}scores.json", args.prefix))
