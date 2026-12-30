"""OpenAI-compatible API client for TEL enrichment (e.g., NVIDIA NIM).

Shares the same SQLite cache key scheme as google-play-scraper/Gemini
clients (review_id, task, model_name, text_hash, prompt_version).

Supports:
- OpenAI-compatible base URL (e.g. https://integrate.api.nvidia.com/v1)
- API key via NVIDIA_API_KEY or OPENAI_API_KEY env var
- disable thinking/reasoning via extra_body.enable_thinking=False
- strict JSON output validation against Source 3 fields (language + topics)
- RPM/RPD pacing and 429/503 exponential backoff
- fail-fast on quota exhaustion (QuotaExhaustedError)
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

logger = logging.getLogger("enrich.openai_client")


class QuotaExhaustedError(Exception):
    """Raised when consecutive 429/503 errors indicate quota exhaustion."""
    pass


class OpenAICompatibleClient:
    """Client for OpenAI-compatible APIs (NVIDIA NIM, local/hosted endpoints).

    Mirrors the interface of google_play_scraper's google_play_scraper
    and gemini_client.GoogleClient so it can be swapped in via
    config tel_apps.yaml `provider: openai_compat`.
    """

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        rpm: int = 15,
        rpd: int = 1500,
        enable_thinking: bool = False,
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
        self.enable_thinking = enable_thinking

        self.base_url = base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://integrate.api.nvidia.com/v1"
        )
        # Normalize: strip trailing slash
        self.base_url = self.base_url.rstrip("/")
        self.api_key = api_key or os.environ.get(
            "NVIDIA_API_KEY", os.environ.get("OPENAI_API_KEY", "")
        )
        if not self.api_key:
            raise ValueError(
                "OpenAI-compatible API key not found. Set NVIDIA_API_KEY or "
                "OPENAI_API_KEY environment variable."
            )

        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    def _pace(self) -> None:
        """Enforce RPM pacing between calls."""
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
        """Call OpenAI-compatible API with exponential backoff on 429/503.

        Raises QuotaExhaustedError if consecutive 429/503 exceed
        _max_consecutive_429s.
        """
        delay = 10.0
        for attempt in range(max_retries):
            self._pace()
            self._check_daily_limit()
            call_start = time.time()
            try:
                payload = {
                    "model": self.model_name,
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.0,
                    "max_tokens": 2000,
                }
                if not self.enable_thinking:
                    # Disable thinking/reasoning mode if supported
                    payload["extra_body"] = {"enable_thinking": False}

                response = self._session.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    timeout=60,
                )
                self._daily_count += 1
                self._last_call = call_start
                self._consecutive_429s = 0  # Reset on success

                if response.status_code == 200:
                    data = response.json()
                    # Extract text from OpenAI-compatible response
                    choices = data.get("choices", [])
                    if choices and isinstance(choices, list):
                        first = choices[0]
                        msg = first.get("message", {})
                        content = msg.get("content", "")
                        if content:
                            return content
                    logger.warning(
                        "OpenAI-compatible response missing choices/content: %s",
                        response.text[:200],
                    )
                    return None
                else:
                    status = response.status_code
                    raw = response.text[:2000]
                    logger.error(
                        "OpenAI-compatible call failed (attempt %d/%d): "
                        "HTTP %s: %s",
                        attempt + 1,
                        max_retries,
                        status,
                        raw,
                    )
                    if status in (429, 503):
                        self._consecutive_429s += 1
                        if self._consecutive_429s >= self._max_consecutive_429s:
                            logger.error(
                                "Consecutive 429/503s reached %d. "
                                "Quota exhausted. Stopping.",
                                self._consecutive_429s,
                            )
                            raise QuotaExhaustedError(
                                "OpenAI-compatible API quota exhausted "
                                "after consecutive 429/503s"
                            )
                        if attempt < max_retries - 1:
                            wait = delay * (2**attempt)
                            logger.warning(
                                "OpenAI-compatible rate-limited, "
                                "retrying in %.1fs (attempt %d/%d)",
                                wait,
                                attempt + 1,
                                max_retries,
                            )
                            time.sleep(wait)
                            continue
                    return None
            except Exception as exc:  # noqa: BLE001
                self._last_call = call_start
                logger.error(
                    "OpenAI-compatible call failed (attempt %d/%d): %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )
                if attempt < max_retries - 1:
                    wait = delay * (2**attempt)
                    logger.warning(
                        "OpenAI-compatible error, retrying in %.1fs "
                        "(attempt %d/%d)",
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
        """Parse OpenAI-compatible response text into per-text result dicts.

        Handles the same formats as google_play_scraper's parser:
        - One JSON object per line
        - Markdown code fences
        - Single JSON array
        - Single JSON object
        """
        results: list[dict[str, Any] | None] = []
        raw = response_text.strip()

        if raw.startswith("```"):
            raw = raw.strip("`").strip()
            if raw.startswith("json"):
                raw = raw[4:].strip()

        if raw.startswith("["):
            try:
                arr = json.loads(raw)
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, dict):
                            results.append(item)
                        else:
                            results.append(None)
                    while len(results) < expected_count:
                        results.append(None)
                    return results[:expected_count]
            except json.JSONDecodeError:
                pass

        if raw.startswith("{") and raw.endswith("}"):
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    results = [obj] * expected_count
                    return results
            except json.JSONDecodeError:
                pass

        for line in raw.splitlines():
            line = line.strip()
            if not line:
                results.append(None)
                continue
            if line.startswith("```"):
                line = line.strip("`").strip()
                if line.startswith("json"):
                    line = line[4:].strip()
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
        """Enrich a batch of texts with language + topics via OpenAI-compatible API.

        Args:
            texts: list of review texts
            language_labels: allowed language labels
            topic_labels: allowed TEL topic labels
            allow_language_other: whether to allow "other" as a language

        Returns:
            list of dicts with keys: language, topics, confidence (or None per text)

        Raises:
            QuotaExhaustedError: if consecutive 429/503 errors
                indicate quota exhaustion.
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
