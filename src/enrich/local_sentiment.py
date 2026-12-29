"""Local sentiment analysis using alger-ia/dziribert_sentiment via transformers."""

from __future__ import annotations

import importlib.util
import logging
from typing import Any

logger = logging.getLogger("enrich.local_sentiment")

# Map model output labels to canonical sentiment labels
_LABEL_MAP = {
    "POSITIVE": "positive",
    "NEGATIVE": "negative",
    "NEUTRAL": "neutral",
    "positive": "positive",
    "negative": "negative",
    "neutral": "neutral",
    "pos": "positive",
    "neg": "negative",
    "neu": "neutral",
    "LABEL_0": "negative",
    "LABEL_1": "neutral",
    "LABEL_2": "positive",
}

_REQUIRED_DEPS = ("transformers", "torch")


class LocalSentiment:
    """Wrapper around alger-ia/dziribert_sentiment for local sentiment inference.

    Raises RuntimeError if transformers or torch is unavailable — no silent fallback.
    """

    def __init__(self, model_name: str = "alger-ia/dziribert_sentiment") -> None:
        self.model_name = model_name
        self._pipeline = None
        self._check_deps()
        self._init_model()

    def _check_deps(self) -> None:
        """Ensure transformers and torch are installed; raise if missing."""
        missing = [d for d in _REQUIRED_DEPS if not importlib.util.find_spec(d)]
        if missing:
            raise RuntimeError(
                f"Local sentiment requires missing dependencies: {', '.join(missing)}. "
                f"Install with: uv pip install --python .venv/bin/python {' '.join(missing)}"
            )

    def _init_model(self) -> None:
        """Lazy-load the transformers pipeline."""
        try:
            from transformers import pipeline  # type: ignore

            self._pipeline = pipeline(
                "sentiment-analysis", model=self.model_name
            )
            logger.info("Local sentiment model loaded: %s", self.model_name)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to load local sentiment model '{self.model_name}': {exc}"
            ) from exc

    def predict(self, text: str | None) -> dict[str, Any]:
        """Predict sentiment for a single text.

        Returns:
            dict with keys: sentiment (negative/neutral/positive), confidence (float), model (str)
        """
        result: dict[str, Any] = {
            "sentiment": "neutral",
            "confidence": 0.0,
            "model": self.model_name,
            "error": None,
        }

        if not text or not text.strip():
            return result

        try:
            output = self._pipeline(text[:512])
            if isinstance(output, list) and len(output) > 0:
                pred = output[0]
                label = str(pred.get("label", "neutral"))
                score = float(pred.get("score", 0.0))
                result["sentiment"] = _LABEL_MAP.get(label, "neutral")
                result["confidence"] = score
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local sentiment inference failed: %s", exc)
            result["error"] = str(exc)

        return result
