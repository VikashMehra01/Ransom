from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from ransomware_model import FEATURE_NAMES, RansomwareDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Gradient Boosting ransomware detector from a CSV dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to CSV containing features and label column.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default="label",
        help="Name of binary label column (0 = benign, 1 = ransomware).",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("ransomware_gbt.joblib"),
        help="Where to save trained model.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split size between 0 and 1.",
    )
    return parser.parse_args()


def load_dataset(csv_path: Path, label_col: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)

    missing_features = [f for f in FEATURE_NAMES if f not in df.columns]
    if missing_features:
        raise ValueError(
            f"Dataset is missing required feature columns: {missing_features}"
        )
    if label_col not in df.columns:
        raise ValueError(
            f"Dataset is missing label column '{label_col}'. "
            f"Available columns: {list(df.columns)}"
        )

    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df[label_col].to_numpy(dtype=int)
    return X, y


def main() -> None:
    args = parse_args()
    X, y = load_dataset(args.data, args.label_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    detector = RansomwareDetector.new_default()
    detector.train(X_train, y_train)

    y_pred = detector.model.predict(X_test)

    print("=== Evaluation ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification report:")
    print(classification_report(y_test, y_pred, digits=4))

    detector.save(args.model_out)
    print(f"Saved model to: {args.model_out.resolve()}")


if __name__ == "__main__":
    main()
