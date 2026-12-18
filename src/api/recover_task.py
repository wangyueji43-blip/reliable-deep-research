"""Inspect a task or recover it after all workers have been stopped."""

import argparse
import sys
import asyncio
from datetime import datetime
from uuid import UUID

from api.main import get_database_uri
from api.repository import ResearchTaskRepository


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id", type=UUID)
    parser.add_argument("--stopped-at-version", type=datetime.fromisoformat,
                        help="Exact updated_at from inspection. Stop workers first.")
    args = parser.parse_args()
    repository = ResearchTaskRepository(get_database_uri())
    await repository.open()
    try:
        task_id = str(args.task_id)
        if args.stopped_at_version is not None:
            if args.stopped_at_version.tzinfo is None:
                parser.error("Include the timezone in updated_at")
            if not await repository.recover_stopped_task(task_id, args.stopped_at_version):
                parser.error("Task changed or is no longer pending/running")
        task = await repository.get_by_id(task_id)
        print(task.task_id, task.status.value, task.updated_at.isoformat())
    finally:
        await repository.close()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
