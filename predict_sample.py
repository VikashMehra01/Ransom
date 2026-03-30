from __future__ import annotations

import argparse
import json
from pathlib import Path

from ransomware_model import FEATURE_NAMES, RansomwareDetector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict ransomware (0/1) for a single sample using a saved model."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("ransomware_gbt.joblib"),
        help="Path to trained model file.",
    )
    parser.add_argument(
        "--features",
        type=str,
        required=True,
        help=(
            "JSON array with 7 values in this exact order: "
            f"{FEATURE_NAMES}"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    vector = json.loads(args.features)
    detector = RansomwareDetector.load(args.model)

    pred = detector.predict_label(vector)
    prob = detector.predict_proba_ransomware(vector)

    print(f"Prediction (0=benign, 1=ransomware): {pred}")
    print(f"P(ransomware=1): {prob:.6f}")


if __name__ == "__main__":
    main()
