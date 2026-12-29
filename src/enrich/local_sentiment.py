"""Local sentiment analysis using alger-ia/dziribert_sentiment via transformers."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("enrich.local_sentiment")

# Map model output labels to canonical sentiment labels
_LABEL_MAP = {
    "POSITIVE": "pos",
    "NEGATIVE": "neg",
    "NEUTRAL": "neu",
    "positive": "pos",
    "negative": "neg",
    "neutral": "neu",
    "pos": "pos",
    "neg": "neg",
    "neu": "neu",
    "LABEL_0": "neg",
    "LABEL_1": "neu",
    "LABEL_2": "pos",
}


class LocalSentiment:
    """Wrapper around alger-ia/dziribert_sentiment for local sentiment inference."""

    def __init__(self, model_name: str = "alger-ia/dziribert_sentiment") -> None:
        self.model_name = model_name
        self._pipeline = None
        self._available = False
        self._init_model()

    def _init_model(self) -> None:
        """Lazy-load the transformers pipeline."""
        try:
            from transformers import pipeline  # type: ignore

            self._pipeline = pipeline(
                "sentiment-analysis", model=self.model_name
            )
            self._available = True
            logger.info("Local sentiment model loaded: %s", self.model_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Local sentiment model unavailable (%s): %s", self.model_name, exc
            )
            self._available = False

    def is_available(self) -> bool:
        return self._available and self._pipeline is not None

    def predict(self, text: str | None) -> dict[str, Any]:
        """Predict sentiment for a single text.

        Returns:
            dict with keys: sentiment (pos/neu/neg), confidence (float), model (str)
        """
        result: dict[str, Any] = {
            "sentiment": "neu",
            "confidence": 0.0,
            "model": self.model_name,
            "error": None,
        }

        if not self.is_available():
            result["error"] = "local_sentiment_unavailable"
            return result

        if not text or not text.strip():
            result["sentiment"] = "neu"
            result["confidence"] = 0.0
            return result

        try:
            output = self._pipeline(text[:512])
            if isinstance(output, list) and len(output) > 0:
                pred = output[0]
                label = str(pred.get("label", "neu"))
                score = float(pred.get("score", 0.0))
                result["sentiment"] = _LABEL_MAP.get(label, "neu")
                result["confidence"] = score
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local sentiment inference failed: %s", exc)
            result["error"] = str(exc)

        return result
