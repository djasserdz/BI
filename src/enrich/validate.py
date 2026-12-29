"""Strict enum validation with one retry; quarantine failures without storing invalid rows."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("enrich.validate")

SENTIMENT_LABELS = {"negative", "neutral", "positive"}
LANGUAGE_LABELS = {"darija_ar", "darija_lat", "ar_msa", "fr", "en"}


def validate_sentiment(
    result: dict[str, Any] | None, allowed: set[str]
) -> tuple[bool, dict[str, Any] | None]:
    """Validate a sentiment result.

    Returns (is_valid, cleaned_result_or_None).
    """
    if result is None:
        return False, None

    sentiment = result.get("sentiment")
    if sentiment not in allowed:
        logger.warning("Invalid sentiment value: %r", sentiment)
        return False, None

    confidence = result.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return True, {
        "sentiment": sentiment,
        "confidence": max(0.0, min(1.0, confidence)),
        "model": result.get("model", "local"),
        "error": result.get("error"),
    }


def validate_language(
    result: dict[str, Any] | None, allowed: set[str]
) -> tuple[bool, dict[str, Any] | None]:
    """Validate a language detection result."""
    if result is None:
        return False, None

    language = result.get("language")
    if language not in allowed:
        logger.warning("Invalid language value: %r", language)
        return False, None

    confidence = result.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return True, {
        "language": language,
        "confidence": max(0.0, min(1.0, confidence)),
        "model": result.get("model", "gemini"),
        "error": result.get("error"),
    }


def validate_topics(
    result: dict[str, Any] | None, allowed: set[str]
) -> tuple[bool, dict[str, Any] | None]:
    """Validate a multi-label topics result."""
    if result is None:
        return False, None

    topics = result.get("topics", [])
    if not isinstance(topics, list):
        logger.warning("Topics is not a list: %r", topics)
        return False, None

    # Filter to allowed labels only
    valid_topics = [t for t in topics if t in allowed]
    if not valid_topics:
        logger.warning("No valid topics in result: %r", topics)
        return False, None

    confidence = result.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return True, {
        "topics": sorted(set(valid_topics)),
        "confidence": max(0.0, min(1.0, confidence)),
        "model": result.get("model", "gemini"),
        "error": result.get("error"),
    }


class ValidationResult:
    """Outcome of validation: valid result, or needs quarantine."""

    def __init__(
        self,
        is_valid: bool,
        cleaned: dict[str, Any] | None = None,
        retry: bool = False,
    ) -> None:
        self.is_valid = is_valid
        self.cleaned = cleaned
        self.retry = retry
