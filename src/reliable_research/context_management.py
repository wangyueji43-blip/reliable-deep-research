"""Deterministic context-budget utilities."""

import hashlib
import re

from collections import defaultdict
from urllib.parse import urlparse

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
)

from reliable_research.state import (
    Evidence,
    Source,
    evidence_reducer,
)


_ASCII_TERM_PATTERN = re.compile(r"[a-z0-9_]{2,}")
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]+")


def _text_terms(value: str) -> set[str]:
    """Extract simple English words and Chinese bigrams."""

    lowered = value.lower()
    terms = set(_ASCII_TERM_PATTERN.findall(lowered))

    for segment in _CJK_PATTERN.findall(lowered):
        if len(segment) == 1:
            terms.add(segment)
            continue

        terms.update(
            segment[index:index + 2]
            for index in range(len(segment) - 1)
        )

    return terms


def estimate_relevance(
    *,
    research_task: str,
    query: str,
    title: str,
    text: str,
) -> float:
    """Estimate relevance without another model call."""

    target_terms = _text_terms(
        f"{research_task} {query}"
    )
    candidate_terms = _text_terms(
        f"{title} {text}"
    )

    if not target_terms or not candidate_terms:
        return 0.0

    coverage = len(
        target_terms & candidate_terms
    ) / len(target_terms)

    return round(min(1.0, coverage), 4)


def estimate_authority(source: Source) -> float:
    """Estimate source authority from transparent URL rules."""

    hostname = (
        urlparse(str(source.url)).hostname
        or ""
    ).lower()

    if hostname.endswith((".gov", ".gov.cn")):
        return 1.0

    if hostname.endswith((".edu", ".edu.cn", ".ac.uk")):
        return 0.9

    if any(
        marker in hostname
        for marker in (
            "docs.",
            "developer.",
            "reference.",
            "arxiv.org",
            "nature.com",
            "science.org",
            "github.com",
        )
    ):
        return 0.85

    if any(
        marker in hostname
        for marker in (
            "medium.com",
            "dev.to",
            "youtube.com",
        )
    ):
        return 0.4

    if source.provider.startswith("internal"):
        return 0.8

    return 0.6


def select_relevant_excerpt(
    *,
    text: str,
    research_task: str,
    query: str,
    max_chars: int = 600,
) -> str:
    """Select a coherent, task-relevant window from source text."""

    normalized = " ".join(text.split())

    if len(normalized) <= max_chars:
        return normalized

    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"(?<=[。！？.!?])\s*|\n+",
            normalized,
        )
        if sentence.strip()
    ]

    if len(sentences) <= 1:
        return normalized[:max_chars].rstrip()

    target_terms = _text_terms(
        f"{research_task} {query}"
    )
    sentence_scores = [
        len(target_terms & _text_terms(sentence))
        for sentence in sentences
    ]
    best_index = max(
        range(len(sentences)),
        key=lambda index: sentence_scores[index],
    )

    selected_indexes = [best_index]
    left = best_index - 1
    right = best_index + 1

    while left >= 0 or right < len(sentences):
        candidates = []

        if left >= 0:
            candidates.append(left)

        if right < len(sentences):
            candidates.append(right)

        next_index = max(
            candidates,
            key=lambda index: (
                sentence_scores[index],
                -abs(index - best_index),
            ),
        )
        prospective = " ".join(
            sentences[index]
            for index in sorted(
                [*selected_indexes, next_index]
            )
        )

        if len(prospective) > max_chars:
            if next_index == left:
                left -= 1
            else:
                right += 1
            continue

        selected_indexes.append(next_index)

        if next_index == left:
            left -= 1
        else:
            right += 1

    excerpt = " ".join(
        sentences[index]
        for index in sorted(selected_indexes)
    )

    return excerpt[:max_chars].rstrip()


def source_to_evidence(
    *,
    source: Source,
    research_task: str,
    query: str,
    max_excerpt_chars: int = 600,
) -> Evidence:
    """Create one deterministic evidence item from a source."""

    normalized_task = (
        research_task.strip()
        or query.strip()
        or source.title.strip()
    )
    normalized_query = (
        query.strip()
        or normalized_task
    )
    source_text = (
        source.snippet.strip()
        or source.title.strip()
    )
    excerpt = select_relevant_excerpt(
        text=source_text,
        research_task=normalized_task,
        query=normalized_query,
        max_chars=max_excerpt_chars,
    )
    identity = "|".join(
        (
            source.source_id,
            normalized_task.lower(),
            " ".join(excerpt.lower().split()),
        )
    )
    evidence_id = hashlib.sha256(
        identity.encode("utf-8")
    ).hexdigest()[:20]

    return Evidence(
        evidence_id=evidence_id,
        source_id=source.source_id,
        research_task=normalized_task,
        query=normalized_query,
        excerpt=excerpt,
        relevance_score=estimate_relevance(
            research_task=normalized_task,
            query=normalized_query,
            title=source.title,
            text=excerpt,
        ),
        authority_score=estimate_authority(source),
    )


def _evidence_text_length(item: Evidence) -> int:
    return len(item.excerpt) + len(item.research_task) + 80


def select_evidence_within_budget(
    evidence: list[Evidence],
    max_chars: int,
    max_items: int | None = None,
) -> list[Evidence]:
    """Select complete evidence with task coverage before score."""

    if max_chars <= 0:
        raise ValueError(
            "max_chars must be greater than zero."
        )

    unique = evidence_reducer([], evidence)
    by_task: dict[str, list[Evidence]] = defaultdict(list)

    for item in unique:
        by_task[item.research_task].append(item)

    for items in by_task.values():
        items.sort(
            key=lambda item: (
                item.selection_score,
                item.evidence_id,
            ),
            reverse=True,
        )

    selected: list[Evidence] = []
    selected_ids: set[str] = set()
    remaining = max_chars

    def try_add(item: Evidence) -> bool:
        nonlocal remaining

        if item.evidence_id in selected_ids:
            return False

        if max_items is not None and len(selected) >= max_items:
            return False

        required = _evidence_text_length(item)

        if required > remaining:
            return False

        selected.append(item)
        selected_ids.add(item.evidence_id)
        remaining -= required
        return True

    # First preserve breadth: one best item for every research task.
    task_order = sorted(
        by_task,
        key=lambda task: (
            by_task[task][0].selection_score,
            task,
        ),
        reverse=True,
    )

    for task in task_order:
        for candidate in by_task[task]:
            if try_add(candidate):
                break

    # Then spend the remaining budget on the strongest unused items.
    remaining_items = sorted(
        (
            item
            for item in unique
            if item.evidence_id not in selected_ids
        ),
        key=lambda item: (
            item.selection_score,
            item.evidence_id,
        ),
        reverse=True,
    )

    for item in remaining_items:
        try_add(item)

    return selected


def format_evidence_context(
    *,
    evidence: list[Evidence],
    sources: list[Source],
    max_chars: int,
    max_sources: int | None = None,
) -> tuple[str, list[Evidence]]:
    """Select evidence and format it with stable source citations."""

    visible_sources = (
        sources[:max_sources]
        if max_sources is not None
        else sources
    )
    source_indexes = {
        source.source_id: index
        for index, source in enumerate(
            visible_sources,
            start=1,
        )
    }
    eligible = [
        item
        for item in evidence
        if item.source_id in source_indexes
    ]
    selected = select_evidence_within_budget(
        eligible,
        max_chars=max_chars,
        max_items=max_sources,
    )
    blocks = [
        (
            f"Evidence [{source_indexes[item.source_id]}]\n"
            f"Research task: {item.research_task}\n"
            f"Excerpt: {item.excerpt}\n"
            f"Relevance: {item.relevance_score:.2f}; "
            f"authority: {item.authority_score:.2f}"
        )
        for item in selected
    ]

    return "\n\n".join(blocks), selected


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

    # Reserve space for at least one character per retained item.
    max_items = (max_chars + len(separator)) // (1 + len(separator))
    normalized_items = normalized_items[:max_items]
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
