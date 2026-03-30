from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier


FEATURE_NAMES = [
    "entropy_avg",
    "file_write_count",
    "file_rename_count",
    "high_entropy_writes",
    "extension_changes",
    "directory_scan_count",
    "honeyfile_touched",
]


def _validate_vector(vector: Sequence[float]) -> np.ndarray:
    if len(vector) != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features, got {len(vector)}. "
            f"Order must be: {FEATURE_NAMES}"
        )
    return np.asarray(vector, dtype=float).reshape(1, -1)


@dataclass
class RansomwareDetector:
    model: GradientBoostingClassifier

    @classmethod
    def new_default(cls) -> "RansomwareDetector":
        model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        return cls(model=model)

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict_label(self, feature_vector: Sequence[float]) -> int:
        x = _validate_vector(feature_vector)
        return int(self.model.predict(x)[0])

    def predict_proba_ransomware(self, feature_vector: Sequence[float]) -> float:
        x = _validate_vector(feature_vector)
        # Binary model: index 1 is probability for ransomware class.
        return float(self.model.predict_proba(x)[0][1])

    def save(self, model_path: str | Path) -> None:
        payload = {
            "model": self.model,
            "feature_names": FEATURE_NAMES,
        }
        joblib.dump(payload, model_path)

    @classmethod
    def load(cls, model_path: str | Path) -> "RansomwareDetector":
        payload = joblib.load(model_path)
        saved_features = payload.get("feature_names")
        if saved_features != FEATURE_NAMES:
            raise ValueError(
                "Feature schema mismatch between saved model and current code. "
                f"Saved: {saved_features}, current: {FEATURE_NAMES}"
            )
        return cls(model=payload["model"])
