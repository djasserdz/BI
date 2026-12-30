"""Gemini API client with batched calls, exponential backoff on 429, and RPM/RPD pacing.

Migrated from deprecated google.generativeai to google.genai.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

logger = logging.getLogger("enrich.gemini")

_genai = None


class QuotaExhaustedError(Exception):
    """Raised when consecutive 429 errors indicate the API quota is exhausted."""
    pass


def _get_genai():
    global _genai
    if _genai is None:
        from google import genai  # type: ignore
        _genai = genai
    return _genai


class GeminiClient:
    """Client for Gemini API with rate-limit pacing and exponential backoff.

    Uses google.genai SDK (not deprecated google.generativeai).
    Enforces RPM pacing between calls.
    """

    def __init__(
        self,
        model: str,
        rpm: int = 15,
        rpd: int = 1500,
        api_key: str | None = None,
    ) -> None:
        self.model_name = model
        self.rpm = rpm
        self.rpd = rpd
        self.min_interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last_call = 0.0
        self._daily_count = 0
        self._daily_reset = time.time() + 86400
        self._consecutive_429s = 0
        self._max_consecutive_429s = 3

        genai_mod = _get_genai()
        # Resolve API key: parameter > GOOGLE_API_KEY env var
        resolved_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if resolved_key:
            self._client = genai_mod.Client(api_key=resolved_key)
        else:
            self._client = genai_mod.Client()

    def _pace(self) -> None:
        """Enforce RPM pacing between calls based on call START time."""
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            sleep_for = self.min_interval - elapsed
            logger.debug("RPM pacing: sleeping %.2fs", sleep_for)
            time.sleep(sleep_for)

    def _check_daily_limit(self) -> None:
        """Reset daily counter and check RPD limit."""
        now = time.time()
        if now > self._daily_reset:
            self._daily_count = 0
            self._daily_reset = now + 86400
        if self._daily_count >= self.rpd:
            raise RuntimeError(
                f"Daily request limit ({self.rpd}) reached. "
                f"Reset at {self._daily_reset}"
            )

    def _call_with_backoff(
        self, prompt: str, max_retries: int = 3
    ) -> str | None:
        """Call Gemini with exponential backoff on 429 errors.

        Logs the exact exception, HTTP status, and raw response text
        so failures are visible instead of silently returning None.

        Raises QuotaExhaustedError if consecutive 429s exceed
        _max_consecutive_429s.
        """
        delay = 10.0
        for attempt in range(max_retries):
            self._pace()
            self._check_daily_limit()
            call_start = time.time()
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                )
                self._daily_count += 1
                self._last_call = call_start
                self._consecutive_429s = 0  # Reset on success
                if response and response.text:
                    return response.text
                logger.warning("Empty response from Gemini (no text content)")
                return None
            except Exception as exc:  # noqa: BLE001
                self._last_call = call_start  # Update last call time even on failure
                msg = str(exc)
                is_429 = (
                    "429" in msg
                    or "quota" in msg.lower()
                    or "rate" in msg.lower()
                )
                # Log the full error detail including raw response
                logger.error(
                    "Gemini call failed (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )
                # Try to extract HTTP status and raw body from the exception
                raw_resp = getattr(exc, "response", None)
                if raw_resp is not None:
                    logger.error(
                        "HTTP status: %s, raw response: %s",
                        getattr(raw_resp, "status_code", "unknown"),
                        getattr(raw_resp, "text", "no text")[:2000],
                    )
                if is_429:
                    self._consecutive_429s += 1
                    if self._consecutive_429s >= self._max_consecutive_429s:
                        logger.error(
                            "Consecutive 429s reached %d. Quota exhausted. Stopping.",
                            self._consecutive_429s,
                        )
                        raise QuotaExhaustedError(
                            "Gemini API quota exhausted after consecutive 429s"
                        )
                    if attempt < max_retries - 1:
                        wait = delay * (2**attempt)
                        logger.warning(
                            "Gemini 429/rate-limited, retrying in %.1fs (attempt %d/%d)",
                            wait,
                            attempt + 1,
                            max_retries,
                        )
                        time.sleep(wait)
                        continue
                return None
        return None

    @staticmethod
    def _parse_response_lines(
        response_text: str, expected_count: int
    ) -> list[dict[str, Any] | None]:
        """Parse Gemini response text into a list of per-text result dicts.

        Handles:
        - One JSON object per line
        - Markdown code fences (```json ... ```)
        - A single JSON array containing multiple objects
        - A single JSON object (applied to all texts)
        - Mixed text with embedded JSON objects
        """
        results: list[dict[str, Any] | None] = []
        raw = response_text.strip()

        # Strip outer markdown code fences if the whole response is wrapped
        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        # Try parsing as a single JSON array first
        if raw.startswith("["):
            try:
                arr = json.loads(raw)
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict):
                            results.append(item)
                        else:
                            results.append(None)
                    # Pad/truncate to expected count
                    while len(results) < expected_count:
                        results.append(None)
                    return results[:expected_count]
            except json.JSONDecodeError:
                pass  # Fall through to line-by-line parsing

        # Try parsing as a single JSON object (apply to all texts)
        if raw.startswith("{") and raw.endswith("}"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    results = [obj] * expected_count
                    return results
            except json.JSONDecodeError:
                pass

        # Line-by-line parsing
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                results.append(None)
                continue
            # Strip inline markdown code fences
            if line.startswith("```"):
                line = line.strip("`").strip()
                if line.startswith("json"):
                    line = line[4:].strip()
            # Extract JSON object from line if embedded in text
            start = line.find("{")
            end = line.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    obj = json.loads(line[start : end + 1])
                    results.append(obj)
                except json.JSONDecodeError:
                    results.append(None)
            else:
                try:
                    obj = json.loads(line)
                    results.append(obj)
                except json.JSONDecodeError:
                    results.append(None)

        # Pad to match input length
        while len(results) < expected_count:
            results.append(None)
        return results[:expected_count]

    def enrich_batch(
        self,
        texts: list[str],
        language_labels: list[str],
        topic_labels: list[str],
        allow_language_other: bool = False,
    ) -> list[dict[str, Any] | None]:
        """Enrich a batch of texts with language + topics in a single Gemini call.

        Args:
            texts: list of review texts
            language_labels: allowed language labels
            topic_labels: allowed TEL topic labels
            allow_language_other: whether to allow "other" as a language

        Returns:
            list of dicts with keys: language, topics, confidence (or None per text)

        Raises:
            QuotaExhaustedError: if consecutive 429 errors indicate quota exhaustion.
        """
        lang_list = ", ".join('"' + l + '"' for l in language_labels)
        if allow_language_other:
            lang_list += ', "other"'
        topic_list = ", ".join('"' + l + '"' for l in topic_labels)

        prompt = (
            f"For each text below, detect its language and classify into TEL topics. "
            f"Allowed languages: {lang_list}. "
            f"Allowed topics: {topic_list}. "
            f"For each text, output exactly one JSON object per line with keys: "
            f"'language' (one allowed language string), 'topics' (list of allowed topic strings), "
            f"'confidence' (0-1 float). "
            f"Number each line starting from 1. "
            f"Texts:\n"
            + "\n".join(f"{i+1}. {t[:500]}" for i, t in enumerate(texts))
        )

        response_text = self._call_with_backoff(prompt)
        if response_text is None:
            return [None] * len(texts)

        return self._parse_response_lines(response_text, len(texts))
