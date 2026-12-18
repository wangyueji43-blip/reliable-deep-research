#FastAPI路由
"""FastAPI application for reliable deep research."""

import os
from pathlib import Path
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
from typing import Annotated
from typing import AsyncIterator

from fastapi import (
    BackgroundTasks,
    FastAPI,
    Header,
    HTTPException,
    Request,
    status,
)
from langsmith import trace
from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver,
)

from api.observability import (
    get_current_trace_headers,
)

from api.repository import (
    IdempotencyConflictError,
    ResearchTaskNotFoundError,
    ResearchTaskRepository,
)
from api.schemas import (
    CreateResearchTaskRequest,
    CreateResearchTaskResponse,
    ResearchTaskResponse,
    ResumeResearchTaskRequest,
    RetryResearchTaskRequest,
    TaskOperationResponse,
    TaskStatus,
)
from api.service import (
    InvalidTaskOperationError,
    ResearchTaskService,
)
from reliable_research.graph import (
    build_research_graph,
)




def get_database_uri() -> str:
    """Read the PostgreSQL connection string."""

    database_uri = os.getenv(
        "CHECKPOINT_DB_URI"
    )

    if not database_uri:
        raise RuntimeError(
            "CHECKPOINT_DB_URI is not configured."
        )

    return database_uri


@asynccontextmanager
async def lifespan(
    app: FastAPI,
) -> AsyncIterator[None]:
    """Create and close shared application resources."""

    database_uri = get_database_uri()

    repository = ResearchTaskRepository(
        database_uri=database_uri,
    )

    await repository.open()
    try:
        await repository.setup()
        async with (
            AsyncPostgresSaver.from_conn_string(
                database_uri
            )
        ) as checkpointer:
            await checkpointer.setup()

            graph = build_research_graph(
                checkpointer=checkpointer,
            )

            service = ResearchTaskService(
                repository=repository,
                graph=graph,
            )

            app.state.research_repository = (
                repository
            )

            app.state.research_graph = graph

            app.state.research_service = (
                service
            )

            yield

    finally:
        await repository.close()


app = FastAPI(
    title="Reliable Deep Research API",
    version="0.1.0",
    description=(
        "Durable and idempotent API for running "
        "LangGraph research tasks."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def trace_http_request(
    request: Request,
    call_next,
):
    """Create one LangSmith root span for every HTTP request."""

    path = request.url.path
    method = request.method

    async with trace(
        name=f"{method} {path}",
        run_type="chain",
        inputs={
            "method": method,
            "path": path,
        },
        tags=[
            "fastapi",
            "research-api",
        ],
        metadata={
            "http.method": method,
            "http.path": path,
        },
    ) as http_run:
        response = await call_next(request)

        http_run.end(
            outputs={
                "status_code": (
                    response.status_code
                ),
            },
            metadata={
                "http.status_code": (
                    response.status_code
                ),
            },
        )

        return response


def get_research_service(
    request: Request,
) -> ResearchTaskService:
    """Return the application-scoped service."""

    return request.app.state.research_service


@app.get("/", include_in_schema=False)
async def workspace():
    return FileResponse(Path(__file__).with_name("workspace.html"))


@app.get(
    "/health",
    tags=["system"],
)
async def health_check() -> dict[str, str]:
    """Return application health."""

    return {
        "status": "ok",
    }


@app.post(
    "/research-tasks",
    response_model=CreateResearchTaskResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["research"],
)
async def create_research_task(
    request_body: CreateResearchTaskRequest,
    background_tasks: BackgroundTasks,
    request: Request,
    idempotency_key: Annotated[
        str,
        Header(
            alias="Idempotency-Key",
            pattern=r"\S",
            min_length=1,
            max_length=255,
        ),
    ],
) -> CreateResearchTaskResponse:
    """Create an idempotent research task."""

    service = get_research_service(
        request
    )

    try:
        result = await service.create_task(
            request=request_body,
            idempotency_key=idempotency_key,
        )

    except IdempotencyConflictError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=str(exc),
        ) from exc

    if result.status == TaskStatus.PENDING:
        parent_trace_headers = (
            get_current_trace_headers()
        )

        background_tasks.add_task(
            service.run_task,
            result.task_id,
            parent_trace_headers=(
                parent_trace_headers
            ),
        )

    return result


@app.get(
    "/research-tasks/{task_id}",
    response_model=ResearchTaskResponse,
    tags=["research"],
)
async def get_research_task(
    task_id: str,
    request: Request,
) -> ResearchTaskResponse:
    """Return current task status and output."""

    service = get_research_service(
        request
    )

    try:
        return await service.get_task(
            task_id
        )

    except ResearchTaskNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(exc),
        ) from exc


@app.post(
    "/research-tasks/{task_id}/resume",
    response_model=TaskOperationResponse,
    tags=["research"],
)
async def resume_research_task(
    task_id: str,
    request_body: ResumeResearchTaskRequest,
    request: Request,
) -> TaskOperationResponse:
    """Resume a task waiting at an interrupt."""

    service = get_research_service(
        request
    )

    try:
        result = await service.resume_task(
            task_id=task_id,
            request=request_body,
        )

    except ResearchTaskNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(exc),
        ) from exc

    except InvalidTaskOperationError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=str(exc),
        ) from exc

    if not result.accepted:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=result.message,
        )

    return result


@app.post(
    "/research-tasks/{task_id}/retry",
    response_model=TaskOperationResponse,
    tags=["research"],
)
async def retry_research_task(
    task_id: str,
    request_body: RetryResearchTaskRequest,
    request: Request,
) -> TaskOperationResponse:
    """Retry a failed research task."""

    service = get_research_service(
        request
    )

    try:
        result = await service.retry_task(
            task_id=task_id,
            request=request_body,
        )

    except ResearchTaskNotFoundError as exc:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(exc),
        ) from exc

    if not result.accepted:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=result.message,
        )

    return result
