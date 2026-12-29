"""Local sentiment analysis using alger-ia/dziribert_sentiment via transformers."""

from __future__ import annotations

import importlib.util
import logging
import os
from typing import Any

# Force CPU-only execution to avoid PyTorch CUDA clock errors
# in virtualized/container environments (ApproximateClockToUnixTimeConverter).
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TORCH_CUDA_LAUNCH_BLOCKING"] = "1"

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
        return self.predict_batch([text])[0] if text else {
            "sentiment": "neutral",
            "confidence": 0.0,
            "model": self.model_name,
            "error": None,
        }

    def predict_batch(
        self, texts: list[str | None], batch_size: int = 32
    ) -> list[dict[str, Any]]:
        """Predict sentiment for a batch of texts.

        Args:
            texts: list of text strings (or None for empty)
            batch_size: number of texts per model call

        Returns:
            list of dicts with keys: sentiment, confidence, model, error
        """
        results: list[dict[str, Any]] = []

        # Process in chunks of batch_size
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]

            # Identify non-empty texts and their positions
            non_empty_positions: list[int] = []
            non_empty_texts: list[str] = []
            for j, t in enumerate(chunk):
                if t and t.strip():
                    non_empty_positions.append(j)
                    non_empty_texts.append(t.strip())

            # Default all to neutral
            chunk_results: list[dict[str, Any]] = [
                {
                    "sentiment": "neutral",
                    "confidence": 0.0,
                    "model": self.model_name,
                    "error": None,
                }
            ] * len(chunk)

            if non_empty_texts:
                try:
                    outputs = self._pipeline([t[:512] for t in non_empty_texts])
                    if not isinstance(outputs, list):
                        outputs = [outputs]

                    for pos, pred in zip(non_empty_positions, outputs):
                        label = str(pred.get("label", "neutral"))
                        score = float(pred.get("score", 0.0))
                        chunk_results[pos] = {
                            "sentiment": _LABEL_MAP.get(label, "neutral"),
                            "confidence": score,
                            "model": self.model_name,
                            "error": None,
                        }
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Local sentiment batch inference failed: %s", exc)
                    for pos in non_empty_positions:
                        chunk_results[pos] = {
                            "sentiment": "neutral",
                            "confidence": 0.0,
                            "model": self.model_name,
                            "error": str(exc),
                        }

            results.extend(chunk_results)

        return results
