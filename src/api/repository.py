#postgreSQL任务记录读写
"""PostgreSQL repository for research API tasks."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from api.schemas import TaskStatus


CREATE_RESEARCH_TASKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS research_tasks (
    task_id UUID PRIMARY KEY,

    thread_id VARCHAR(255) NOT NULL UNIQUE,

    idempotency_key VARCHAR(255) NOT NULL UNIQUE,

    question TEXT NOT NULL,

    run_config JSONB NOT NULL
        DEFAULT '{}'::jsonb,

    status VARCHAR(32) NOT NULL,

    final_report TEXT,

    sources JSONB NOT NULL
        DEFAULT '[]'::jsonb,

    errors JSONB NOT NULL
        DEFAULT '[]'::jsonb,

    pending_interrupt JSONB,

    created_at TIMESTAMPTZ NOT NULL
        DEFAULT NOW(),

    updated_at TIMESTAMPTZ NOT NULL
        DEFAULT NOW()
);
"""


@dataclass(frozen=True)
class ResearchTaskRecord:
    """One research task loaded from PostgreSQL."""

    task_id: str
    thread_id: str
    idempotency_key: str
    question: str
    run_config: dict[str, Any]
    status: TaskStatus
    final_report: str | None
    sources: list[dict[str, Any]]
    errors: list[dict[str, Any]]
    pending_interrupt: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_row(
        cls,
        row: dict[str, Any],
    ) -> "ResearchTaskRecord":
        """Convert a PostgreSQL row into a task record."""

        return cls(
            task_id=str(row["task_id"]),
            thread_id=row["thread_id"],
            idempotency_key=(
                row["idempotency_key"]
            ),
            question=row["question"],
            run_config=row["run_config"],
            status=TaskStatus(row["status"]),
            final_report=row["final_report"],
            sources=row["sources"],
            errors=row["errors"],
            pending_interrupt=(
                row["pending_interrupt"]
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


class IdempotencyConflictError(ValueError):
    """Raised when one key is reused for another request."""


class ResearchTaskNotFoundError(LookupError):
    """Raised when a research task does not exist."""


class ResearchTaskRepository:
    """Persist and update research task metadata."""

    def __init__(
        self,
        database_uri: str,
    ) -> None:
        self._pool = AsyncConnectionPool(
            conninfo=database_uri,
            min_size=1,
            max_size=10,
            open=False,
            kwargs={
                "row_factory": dict_row,
            },
        )

    async def open(self) -> None:
        """Open the connection pool."""

        await self._pool.open()

    async def close(self) -> None:
        """Close the connection pool."""

        await self._pool.close()

    async def setup(self) -> None:
        """Create the research task table."""

        async with self._pool.connection() as connection:
            await connection.execute(
                CREATE_RESEARCH_TASKS_TABLE_SQL
            )

    async def create_or_get(
        self,
        *,
        idempotency_key: str,
        question: str,
        run_config: dict[str, Any],
    ) -> tuple[
        ResearchTaskRecord,
        bool,
    ]:
        """Create a task or return the existing task.

        The returned boolean is True only when a new
        database row was created.
        """

        task_id = str(uuid4())
        thread_id = task_id

        insert_sql = """
        INSERT INTO research_tasks (
            task_id,
            thread_id,
            idempotency_key,
            question,
            run_config,
            status
        )
        VALUES (
            %s,
            %s,
            %s,
            %s,
            %s,
            %s
        )
        ON CONFLICT (idempotency_key)
        DO NOTHING
        RETURNING *;
        """

        select_sql = """
        SELECT *
        FROM research_tasks
        WHERE idempotency_key = %s;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                insert_sql,
                (
                    task_id,
                    thread_id,
                    idempotency_key,
                    question,
                    Jsonb(run_config),
                    TaskStatus.PENDING.value,
                ),
            )

            inserted_row = await cursor.fetchone()

            if inserted_row is not None:
                return (
                    ResearchTaskRecord.from_row(
                        inserted_row
                    ),
                    True,
                )

            cursor = await connection.execute(
                select_sql,
                (idempotency_key,),
            )

            existing_row = await cursor.fetchone()

        if existing_row is None:
            raise RuntimeError(
                "The idempotency key conflicted, "
                "but the existing task could not "
                "be loaded."
            )

        existing_task = (
            ResearchTaskRecord.from_row(
                existing_row
            )
        )

        if (
            existing_task.question != question
            or existing_task.run_config
            != run_config
        ):
            raise IdempotencyConflictError(
                "The idempotency key has already "
                "been used with a different "
                "request payload."
            )

        return existing_task, False

    async def get_by_id(
        self,
        task_id: str,
    ) -> ResearchTaskRecord:
        """Load one research task by its identifier."""

        query = """
        SELECT *
        FROM research_tasks
        WHERE task_id = %s;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (task_id,),
            )

            row = await cursor.fetchone()

        if row is None:
            raise ResearchTaskNotFoundError(
                f"Research task does not exist: "
                f"{task_id}"
            )

        return ResearchTaskRecord.from_row(row)

    async def claim_for_execution(
        self,
        task_id: str,
    ) -> ResearchTaskRecord | None:
        """Atomically claim a pending task for execution.

        None means another process has already claimed
        the task or the task cannot currently run.
        """

        query = """
        UPDATE research_tasks
        SET
            status = %s,
            updated_at = NOW()
        WHERE
            task_id = %s
            AND status = %s
        RETURNING *;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (
                    TaskStatus.RUNNING.value,
                    task_id,
                    TaskStatus.PENDING.value,
                ),
            )

            row = await cursor.fetchone()

        if row is None:
            return None

        return ResearchTaskRecord.from_row(row)

    async def mark_waiting(
        self,
        *,
        task_id: str,
        pending_interrupt: dict[str, Any],
    ) -> ResearchTaskRecord:
        """Mark a task as waiting for external input."""

        query = """
        UPDATE research_tasks
        SET
            status = %s,
            pending_interrupt = %s,
            updated_at = NOW()
        WHERE task_id = %s AND status = 'running'
        RETURNING *;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (
                    TaskStatus.WAITING.value,
                    Jsonb(pending_interrupt),
                    task_id,
                ),
            )

            row = await cursor.fetchone()

        if row is None:
            return await self.get_by_id(task_id)

        return ResearchTaskRecord.from_row(row)

    async def mark_finished(
        self,
        *,
        task_id: str,
        status: TaskStatus,
        final_report: str,
        sources: list[dict[str, Any]],
        errors: list[dict[str, Any]],
    ) -> ResearchTaskRecord:
        """Store the final task output."""

        if status not in {
            TaskStatus.SUCCESS,
            TaskStatus.PARTIAL,
        }:
            raise ValueError(
                "Finished tasks must have success "
                "or partial status."
            )

        query = """
        UPDATE research_tasks
        SET
            status = %s,
            final_report = %s,
            sources = %s,
            errors = %s,
            pending_interrupt = NULL,
            updated_at = NOW()
        WHERE task_id = %s AND status = 'running'
        RETURNING *;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (
                    status.value,
                    final_report,
                    Jsonb(sources),
                    Jsonb(errors),
                    task_id,
                ),
            )

            row = await cursor.fetchone()

        if row is None:
            return await self.get_by_id(task_id)

        return ResearchTaskRecord.from_row(row)

    async def mark_failed(
        self,
        *,
        task_id: str,
        errors: list[dict[str, Any]],
    ) -> ResearchTaskRecord:
        """Store a terminal task failure."""

        query = """
        UPDATE research_tasks
        SET
            status = %s,
            errors = %s,
            pending_interrupt = NULL,
            updated_at = NOW()
        WHERE task_id = %s AND status = 'running'
        RETURNING *;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (
                    TaskStatus.FAILED.value,
                    Jsonb(errors),
                    task_id,
                ),
            )

            row = await cursor.fetchone()

        if row is None:
            return await self.get_by_id(task_id)

        return ResearchTaskRecord.from_row(row)

    async def claim_for_retry(
        self, task_id: str, updated_at: datetime
    ) -> ResearchTaskRecord | None:
        """Claim the observed failure directly, without exposing a pending task."""
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                """
                UPDATE research_tasks
                SET status = 'running', updated_at = clock_timestamp()
                WHERE task_id = %s AND status = 'failed' AND updated_at = %s
                RETURNING *
                """,
                (task_id, updated_at),
            )
            row = await cursor.fetchone()
        return ResearchTaskRecord.from_row(row) if row else None

    async def recover_stopped_task(
        self, task_id: str, updated_at: datetime
    ) -> bool:
        """Offline repair after stopping workers. Reject stale operator snapshots."""
        error = {
            "stage": "worker_recovery",
            "kind": "internal",
            "message": "Worker stopped before the task was finalized.",
            "retryable": True,
        }
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                """
                UPDATE research_tasks
                SET status = 'failed', updated_at = clock_timestamp(),
                    errors = errors || %s, pending_interrupt = NULL
                WHERE task_id = %s AND status IN ('running', 'pending')
                    AND updated_at = %s
                """,
                (Jsonb([error]), task_id, updated_at),
            )
            return cursor.rowcount == 1

    async def claim_for_resume(
        self,
        *,
        task_id: str,
        interrupt_id: str | None,
    ) -> ResearchTaskRecord | None:
        """Atomically claim a waiting task for resume.

        None means the task is not waiting, the interrupt
        is stale, or another request already claimed it.
        """

        query = """
        UPDATE research_tasks
        SET
            status = %s,
            updated_at = NOW()
        WHERE
            task_id = %s
            AND status = %s
            AND (
                %s::text IS NULL
                OR pending_interrupt ->> 'interrupt_id'
                    = %s
            )
        RETURNING *;
        """

        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                query,
                (
                    TaskStatus.RUNNING.value,
                    task_id,
                    TaskStatus.WAITING.value,
                    interrupt_id,
                    interrupt_id,
                ),
            )

            row = await cursor.fetchone()

        if row is None:
            return None

        return ResearchTaskRecord.from_row(row)
