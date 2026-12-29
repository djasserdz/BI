"""Estimate API requests and runtime before starting enrichment."""

from __future__ import annotations

import logging
import math
from typing import Any

logger = logging.getLogger("enrich.estimator")


def estimate(
    uncached_count: int,
    tasks: list[str],
    rpm: int,
    rpd: int,
    batch_size: int = 25,
) -> dict[str, Any]:
    """Estimate requests and runtime for enrichment.

    Args:
        uncached_count: number of rows needing enrichment (A3)
        tasks: list of tasks (sentiment, language_and_topics)
        rpm: requests per minute limit
        rpd: requests per day limit
        batch_size: number of texts per Gemini batch call (default 25 for pilot)

    Returns:
        dict with estimated requests, minutes, hours, and feasibility
    """
    # Sentiment is local (free, no API calls)
    # language_and_topics uses Gemini (batched, single merged call per batch)
    remote_tasks = [t for t in tasks if t == "language_and_topics"]
    num_remote_tasks = len(remote_tasks)

    # Gemini calls are batched: ceil(uncached / batch_size) per remote task (1 merged task)
    batches_per_task = (
        math.ceil(uncached_count / batch_size) if uncached_count > 0 else 0
    )
    total_gemini_requests = batches_per_task * num_remote_tasks

    # Time estimate: RPM pacing between calls
    min_interval = 60.0 / rpm if rpm > 0 else 0.0
    estimated_seconds = total_gemini_requests * min_interval
    estimated_minutes = estimated_seconds / 60.0
    estimated_hours = estimated_minutes / 60.0

    # Daily limit check
    daily_feasible = total_gemini_requests <= rpd

    result = {
        "uncached_rows": uncached_count,
        "remote_tasks": remote_tasks,
        "batches_per_task": batches_per_task,
        "total_gemini_requests": total_gemini_requests,
        "rpm": rpm,
        "rpd": rpd,
        "estimated_minutes": round(estimated_minutes, 1),
        "estimated_hours": round(estimated_hours, 2),
        "daily_feasible": daily_feasible,
        "local_sentiment_free": True,
    }
    return result


def print_estimate(est: dict[str, Any]) -> None:
    """Print a human-readable estimate."""
    print("=" * 60)
    print("ENRICHMENT ESTIMATE (before starting)")
    print("=" * 60)
    print(f"Uncached rows to enrich: {est['uncached_rows']}")
    print(f"Remote tasks: {', '.join(est['remote_tasks']) or '(none - all local)'}")
    print(f"Gemini batches per task: {est['batches_per_task']}")
    print(f"Total Gemini API requests: {est['total_gemini_requests']}")
    print(f"RPM limit: {est['rpm']}, RPD limit: {est['rpd']}")
    print(f"Estimated runtime: {est['estimated_minutes']} min ({est['estimated_hours']} h)")
    print(f"Daily limit feasible: {'YES' if est['daily_feasible'] else 'NO'}")
    print(f"Local sentiment: local (transformers required, no API calls)")
    print("=" * 60)
