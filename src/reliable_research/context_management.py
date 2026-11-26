"""Deterministic context-budget utilities."""

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
)


def build_balanced_text_context(
    items: list[str],
    max_chars: int,
    separator: str = "\n\n",
) -> str:
    """Fit multiple text items into one fair budget.

    Short items keep their complete content. Remaining
    characters are shared among longer items instead of
    truncating the concatenated text from the end.
    """

    if max_chars <= 0:
        raise ValueError(
            "max_chars must be greater than zero."
        )

    normalized_items = [
        item.strip()
        for item in items
        if isinstance(item, str)
        and item.strip()
    ]

    if not normalized_items:
        return ""

    complete_context = separator.join(
        normalized_items
    )

    if len(complete_context) <= max_chars:
        return complete_context

    separator_budget = len(separator) * (
        len(normalized_items) - 1
    )

    content_budget = max(
        0,
        max_chars - separator_budget,
    )

    allocations = [
        0
        for _ in normalized_items
    ]

    active_indexes = list(
        range(len(normalized_items))
    )

    remaining_budget = content_budget

    while active_indexes and remaining_budget > 0:
        fair_share = max(
            1,
            remaining_budget
            // len(active_indexes),
        )

        next_active_indexes: list[int] = []

        for index in active_indexes:
            remaining_item_length = (
                len(normalized_items[index])
                - allocations[index]
            )

            allocated_now = min(
                fair_share,
                remaining_item_length,
                remaining_budget,
            )

            allocations[index] += allocated_now
            remaining_budget -= allocated_now

            if (
                allocations[index]
                < len(normalized_items[index])
                and remaining_budget > 0
            ):
                next_active_indexes.append(index)

        active_indexes = next_active_indexes

    balanced_items = [
        item[:allocation]
        for item, allocation in zip(
            normalized_items,
            allocations,
        )
    ]

    return separator.join(
        balanced_items
    )[:max_chars]


def select_task_and_latest_exchange(
    messages: list[BaseMessage],
) -> list[BaseMessage]:
    """Keep the initial task and latest tool exchange.

    The complete message history remains in graph state.
    This function only selects the smaller view sent to
    the researcher model for its next decision.
    """

    if not messages:
        return []

    initial_task_message = next(
        (
            message
            for message in messages
            if isinstance(
                message,
                HumanMessage,
            )
        ),
        None,
    )

    latest_ai_index = next(
        (
            index
            for index in range(
                len(messages) - 1,
                -1,
                -1,
            )
            if isinstance(
                messages[index],
                AIMessage,
            )
        ),
        None,
    )

    selected_messages: list[
        BaseMessage
    ] = []

    if initial_task_message is not None:
        selected_messages.append(
            initial_task_message
        )

    if latest_ai_index is not None:
        selected_messages.extend(
            messages[latest_ai_index:]
        )

    if selected_messages:
        return selected_messages

    return messages[-1:]
