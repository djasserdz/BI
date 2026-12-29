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

    Tries CUDA first, falls back to CPU if the CUDA clock fails (common in
    some containerized/virtualized environments).
    """

    def __init__(self, model_name: str = "alger-ia/dziribert_sentiment") -> None:
        self.model_name = model_name
        self._pipeline = None
        self._device: int | str = -1  # -1 = CPU, 0+ = CUDA device index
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
        """Lazy-load the transformers pipeline.

        Attempts CUDA (device=0) first. If the CUDA clock fails
        (ApproximateClockToUnixTimeConverter error, common on some
        containerized/virtualized hosts), falls back to CPU (device=-1).
        """
        import torch

        cuda_available = torch.cuda.is_available()
        device = 0 if cuda_available else -1

        try:
            from transformers import pipeline  # type: ignore

            self._pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                device=device,
            )
            self._device = device
            device_name = "CUDA" if device >= 0 else "CPU"
            logger.info(
                "Local sentiment model loaded: %s on %s", self.model_name, device_name
            )
        except Exception as exc:  # noqa: BLE001
            if device >= 0:
                # CUDA failed (likely clock error), fall back to CPU
                logger.warning(
                    "CUDA inference failed (%s), falling back to CPU", exc
                )
                try:
                    from transformers import pipeline  # type: ignore

                    self._pipeline = pipeline(
                        "sentiment-analysis",
                        model=self.model_name,
                        device=-1,
                    )
                    self._device = -1
                    logger.info(
                        "Local sentiment model loaded: %s on CPU (fallback)",
                        self.model_name,
                    )
                except Exception as exc2:  # noqa: BLE001
                    raise RuntimeError(
                        f"Failed to load local sentiment model '{self.model_name}' "
                        f"on CUDA ({exc}) and CPU ({exc2})"
                    ) from exc2
            else:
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
