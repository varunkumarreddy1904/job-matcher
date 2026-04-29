from __future__ import annotations

import logging
import numpy as np

from app.config import settings
from app.core.exceptions import ModelNotLoadedError
from app.ml.registry import ModelRegistry

logger = logging.getLogger(__name__)


class XGBoostRanker:
    def __init__(self) -> None:
        import threading
        self._model = None
        self._version: str | None = None
        self._confidence_threshold: float = settings.match_confidence_threshold
        self._registry = ModelRegistry(settings.model_registry_path)
        self._last_mtime = 0.0
        self._reload_lock = threading.Lock()
        self._try_load()
        pointer_path = self._registry._pointer
        if pointer_path.exists():
            import os
            self._last_mtime = os.path.getmtime(pointer_path)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _try_load(self) -> None:
        """Silently load the active model from the registry. No-op if none exists."""
        import joblib

        try:
            path = self._registry.get_active_path()
            version = self._registry.get_active_version()
        except FileNotFoundError:
            return
        try:
            self._model = joblib.load(path)
            self._version = version
        except (OSError, Exception):
            return

        # Read per-model confidence threshold from metadata
        try:
            meta = self._registry.get_version_meta(version)
            stored = meta.get("metrics", {}).get("confidence_threshold")
            self._confidence_threshold = (
                float(stored) if stored is not None else settings.match_confidence_threshold
            )
        except Exception:
            self._confidence_threshold = settings.match_confidence_threshold

        logger.info(
            "Ranker loaded model %s with confidence_threshold=%.2f",
            version,
            self._confidence_threshold,
        )

    def reload(self) -> bool:
        """Reload from registry; returns True if a model is now loaded."""
        self._model = None
        self._version = None
        self._confidence_threshold = settings.match_confidence_threshold
        self._try_load()
        return self._model is not None

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @property
    def model_version(self) -> str | None:
        return self._version

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _check_hot_reload(self) -> None:
        """Reload if active_version.txt mtime has changed."""
        import os
        from app.core.cache import lru_cache

        pointer_path = self._registry._pointer
        if not pointer_path.exists():
            return

        current_mtime = os.path.getmtime(pointer_path)
        if self._last_mtime != current_mtime:
            with self._reload_lock:
                if self._last_mtime != current_mtime:
                    self.reload()
                    self._last_mtime = current_mtime
                    lru_cache.clear()

    def predict(self, feature_matrix: np.ndarray) -> np.ndarray:
        """Return calibrated probabilities for every row in *feature_matrix*."""
        self._check_hot_reload()
        if self._model is None:
            raise ModelNotLoadedError(
                "No trained model is loaded. Run bootstrap_synthetic.py first."
            )
        if len(feature_matrix) == 0:
            return np.array([], dtype=np.float32)
        return self._model.predict_proba(feature_matrix)[:, 1]

    def predict_top_k(
        self,
        feature_matrix: np.ndarray,
        candidate_ids: list[int],
        k: int,
    ) -> list[tuple[int, float]]:
        if not candidate_ids:
            return []
        scores = self.predict(feature_matrix)
        ranked = sorted(
            zip(candidate_ids, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:k]


ranker = XGBoostRanker()
