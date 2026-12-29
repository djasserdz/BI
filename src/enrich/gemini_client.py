"""Gemini API client with batched calls, exponential backoff on 429, and RPM/RPD pacing."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger("enrich.gemini")

_genai = None


def _get_genai():
    global _genai
    if _genai is None:
        import google.generativeai as genai  # type: ignore
        _genai = genai
    return _genai


class GeminiClient:
    """Client for Gemini API with rate-limit pacing and exponential backoff."""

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

        genai_mod = _get_genai()
        if api_key:
            genai_mod.configure(api_key=api_key)
        else:
            genai_mod.configure()

        self._model = genai_mod.GenerativeModel(model)

    def _pace(self) -> None:
        """Enforce RPM pacing between calls."""
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)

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
        self, prompt: str, max_retries: int = 5
    ) -> str | None:
        """Call Gemini with exponential backoff on 429 errors."""
        delay = 1.0
        for attempt in range(max_retries):
            self._pace()
            self._check_daily_limit()
            try:
                response = self._model.generate_content(prompt)
                self._daily_count += 1
                self._last_call = time.time()
                if response and response.text:
                    return response.text
                logger.warning("Empty response from Gemini")
                return None
            except Exception as exc:  # noqa: BLE001
                msg = str(exc)
                is_429 = "429" in msg or "quota" in msg.lower() or "rate" in msg.lower()
                if is_429 and attempt < max_retries - 1:
                    wait = delay * (2**attempt)
                    logger.warning(
                        "Gemini 429/rate-limited, retrying in %.1fs (attempt %d/%d)",
                        wait,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(wait)
                    continue
                logger.error("Gemini call failed: %s", exc)
                return None
        return None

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
        """
        lang_list = ", ".join(f'"{l}"' for l in language_labels)
        if allow_language_other:
            lang_list += ', "other"'
        topic_list = ", ".join(f'"{l}"' for l in topic_labels)

        prompt = (
            f"For each text below, detect its language and classify into TEL topics. "
            f"Allowed languages: {lang_list}. "
            f"Allowed topics: {topic_list}. "
            f"For each text, output exactly one JSON object per line with keys: "
            f"'language' (one allowed language string), 'topics' (list of allowed topic strings), "
            f"'confidence' (0-1 float). "
            f"Texts:\n"
            + "\n".join(f"{i+1}. {t[:500]}" for i, t in enumerate(texts))
        )

        response_text = self._call_with_backoff(prompt)
        if response_text is None:
            return [None] * len(texts)

        # Parse line-by-line JSON responses
        results: list[dict[str, Any] | None] = []
        for line in response_text.strip().splitlines():
            line = line.strip()
            if not line:
                results.append(None)
                continue
            # Strip markdown code fences if present
            if line.startswith("```"):
                line = line.strip("`").strip()
                if line.startswith("json"):
                    line = line[4:].strip()
            try:
                obj = json.loads(line)
                results.append(obj)
            except json.JSONDecodeError:
                # Try to find JSON object within the line
                start = line.find("{")
                end = line.rfind("}")
                if start != -1 and end != -1 and end > start:
                    try:
                        obj = json.loads(line[start : end + 1])
                        results.append(obj)
                    except json.JSONDecodeError:
                        results.append(None)
                else:
                    results.append(None)

        # Pad to match input length
        while len(results) < len(texts):
            results.append(None)
        return results[: len(texts)]
