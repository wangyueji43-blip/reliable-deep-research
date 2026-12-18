"""Model initialization for the research workflow."""

import os

from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI




@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """Create and cache the report-generation model."""

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model_name = os.getenv("LLM_MODEL")

    missing_variables = [
        variable_name
        for variable_name, variable_value in {
            "LLM_API_KEY": api_key,
            "LLM_BASE_URL": base_url,
            "LLM_MODEL": model_name,
        }.items()
        if not variable_value
    ]

    if missing_variables:
        raise ValueError(
            "Missing required environment variables: "
            + ", ".join(missing_variables)
        )

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model_name,
        temperature=0,
        max_retries=0,  # Only execute_with_retry owns the retry budget.
    )

def get_planner_model() -> BaseChatModel:
    """Return the model used for research planning."""

    return get_chat_model()


def get_report_model() -> BaseChatModel:
    """Return the model used for report writing."""

    return get_chat_model()

def get_researcher_model() -> BaseChatModel:
    """return the model used by a researcher."""
    
    return get_chat_model()

def get_compression_model() -> BaseChatModel:
    """Return the model used to compress research."""

    return get_chat_model()

def get_supervisor_model() -> BaseChatModel:
    """Return the model used by the supervisor."""

    return get_chat_model()
