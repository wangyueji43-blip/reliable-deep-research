"""Runtime configuration for the research agent."""

from typing import Any, Literal

from langchain_core.runnables import (
    RunnableConfig,
)
from pydantic import (
    BaseModel,
    Field,
)


class ResearchConfig(BaseModel):
    """Runtime rules for one research run."""

    research_mode: Literal["deep", "quick", "auto"] = "deep"
    require_brief_approval: bool = False
    max_concurrent_researchers: int = Field(default=2, ge=1, le=4)
    max_tool_calls_per_round: int = Field(default=4, ge=1, le=16)

    tool_timeout_seconds: float = Field(
        default=45.0,
        gt=0,
        description=(
            "Maximum time allowed for one "
            "tool execution attempt."
        ),
    )

    model_timeout_seconds: float = Field(
        default=120.0,
        gt=0,
        description=(
            "Maximum time allowed for one "
            "model execution attempt."
        ),
    )

    max_tool_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "Maximum retries after the "
            "initial tool attempt."
        ),
    )

    max_model_retries: int = Field(
        default=1,
        ge=0,
        le=3,
        description=(
            "Maximum retries after the "
            "initial model attempt."
        ),
    )

    compression_timeout_seconds: float = Field(
        default=60.0,
        gt=0,
        description=(
            "Maximum time allowed for research "
            "compression. Compression can fall back "
            "to bounded raw notes, so it uses a "
            "smaller budget than critical model calls."
        ),
    )

    max_compression_output_tokens: int = Field(
    default=1200,
    gt=0,
    description=(
        "Maximum output tokens requested from the "
        "research compression model."
    ),
)
    max_compression_retries: int = Field(
        default=0,
        ge=0,
        le=2,
        description=(
            "Retries for research compression. The "
            "default is zero because a deterministic "
            "raw-note fallback is available."
        ),
    )

    report_timeout_seconds: float = Field(
        default=100.0,
        gt=0,
        description=(
            "Maximum time allowed for final report "
            "generation before using an evidence-only "
            "fallback report."
        ),
    )

    max_report_retries: int = Field(
        default=0,
        ge=0,
        le=2,
        description=(
            "Retries for final report generation. The "
            "default is zero to preserve the total run "
            "budget and avoid duplicate long generations."
        ),
    )

    max_report_output_tokens: int = Field(
        default=2000,
        gt=0,
        description=(
            "Maximum output tokens requested from the "
            "final report model."
        ),
    )

    total_run_time_budget_seconds: float = Field(
        default=360.0,
        gt=0,
        description=(
            "Soft wall-clock budget for the complete "
            "research graph. It is used to avoid "
            "starting work that cannot finish in time."
        ),
    )

    minimum_remaining_seconds_for_researcher: float = Field(
        default=150.0,
        gt=0,
        description=(
            "Minimum remaining graph budget required "
            "before the supervisor starts another "
            "research round."
        ),
    )

    retry_base_delay_seconds: float = Field(
        default=0.5,
        ge=0,
        description=(
            "Initial retry delay."
        ),
    )

    retry_max_delay_seconds: float = Field(
        default=8.0,
        gt=0,
        description=(
            "Maximum retry delay."
        ),
    )

    allow_partial_results: bool = Field(
        default=True,
        description=(
            "Whether recoverable partial "
            "results may continue."
        ),
    )

    max_researcher_decision_chars: int = Field(
        default=1200,
        gt=0,
        description=(
            "Maximum accumulated evidence characters "
            "sent to the researcher decision model."
        ),
    )

    max_compression_input_chars: int = Field(
        default=2000,
        gt=0,
        description=(
            "Maximum raw-note characters sent to the "
            "research compression model."
        ),
    )

    max_supervisor_context_chars: int = Field(
        default=3000,
        gt=0,
        description=(
            "Maximum researcher-result characters sent "
            "to the supervisor decision model."
        ),
    )

    max_final_report_context_chars: int = Field(
        default=6000,
        gt=0,
        description=(
            "Maximum researcher-result characters sent "
            "to the final report model."
        ),
    )

    max_final_sources: int = Field(
        default=12,
        gt=0,
        description=(
            "Maximum number of sources exposed to the "
            "final report model."
        ),
    )

    @classmethod
    def from_runnable_config(
        cls,
        config: (
            RunnableConfig | None
        ) = None,
    ) -> "ResearchConfig":
        """Create settings from runtime config."""

        configurable: dict[
            str,
            Any,
        ] = (
            config.get(
                "configurable",
                {},
            )
            if config
            else {}
        )

        known_values = {
            field_name: (
                configurable[field_name]
            )
            for field_name
            in cls.model_fields
            if field_name
            in configurable
        }

        return cls.model_validate(
            known_values
        )
