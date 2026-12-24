from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from gesture_utils import (
    DATASET_DIR,
    MODEL_PATH,
    MOTION_FEATURE_COUNT,
    MOTION_LETTERS,
    STATIC_FEATURE_COUNT,
    STATIC_LETTERS,
    extract_motion_features,
    save_model_bundle,
)


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------
def load_csv_features(
    csv_path: str, expected_feature_count: int
) -> Tuple[List[np.ndarray], List[str]]:
    """Read feature rows and labels from a single letter CSV file."""
    features: List[np.ndarray] = []
    labels: List[str] = []

    if not os.path.isfile(csv_path):
        return features, labels

    with open(csv_path, "r", encoding="utf-8", newline="") as file_obj:
        reader = csv.reader(file_obj)
        next(reader, None)  # Skip header row
        for row in reader:
            if len(row) != expected_feature_count + 1:
                continue
            try:
                label = row[0].strip().upper()
                values = np.array([float(v) for v in row[1:]], dtype=np.float32)
                if np.all(np.isfinite(values)):
                    features.append(values)
                    labels.append(label)
            except ValueError:
                continue

    return features, labels


def load_static_dataset(
    dataset_dir: str = DATASET_DIR,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Load all available static letter datasets (A-I, K-Y)."""
    all_x: List[np.ndarray] = []
    all_y: List[str] = []
    counts: Dict[str, int] = {}

    for letter in STATIC_LETTERS:
        csv_path = os.path.join(dataset_dir, f"{letter}.csv")
        x_rows, y_rows = load_csv_features(csv_path, STATIC_FEATURE_COUNT)
        counts[letter] = len(x_rows)
        all_x.extend(x_rows)
        all_y.extend(y_rows)

    if not all_x:
        raise FileNotFoundError(
            f"No static training data found in '{dataset_dir}'.\n"
            "Run 'python collect_data.py' to record webcam samples or "
            "'python collect_data.py --generate-starter' for the starter dataset."
        )

    return np.vstack(all_x).astype(np.float32), np.array(all_y), counts


def _generate_negative_motion_samples(
    count: int, seed: int = 123
) -> List[np.ndarray]:
    """
    Generate non-J / non-Z negative motion trajectories ('OTHER') such as
    straight lines, circles, vertical bounces, and small hand jitter so the
    motion classifier learns to reject everyday hand movements.
    """
    rng = np.random.default_rng(seed)
    negatives: List[np.ndarray] = []

    for i in range(count):
        kind = i % 5
        x0 = float(rng.uniform(0.3, 0.7))
        y0 = float(rng.uniform(0.3, 0.7))
        span = float(rng.uniform(0.15, 0.35))
        t = np.linspace(0.0, 1.0, 24)

        if kind == 0:
            # Straight line in any direction
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            pts = np.column_stack(
                [x0 + t * span * math.cos(angle), y0 + t * span * math.sin(angle)]
            )
        elif kind == 1:
            # Circle / oval
            angles = np.linspace(0.0, 2.0 * math.pi, 24)
            pts = np.column_stack(
                [x0 + 0.5 * span * np.cos(angles), y0 + 0.5 * span * np.sin(angles)]
            )
        elif kind == 2:
            # Upward arch (inverted U)
            angles = np.linspace(math.pi, 0.0, 24)
            pts = np.column_stack(
                [x0 + 0.5 * span * np.cos(angles), y0 - 0.5 * span * np.sin(angles)]
            )
        elif kind == 3:
            # Vertical up-and-down wave
            pts = np.column_stack(
                [x0 + 0.1 * span * np.sin(2.0 * math.pi * t), y0 - span * np.sin(math.pi * t)]
            )
        else:
            # Random hand drift / micro-jitter
            steps = rng.normal(0.0, 0.015, size=(24, 2))
            pts = np.array([x0, y0]) + np.cumsum(steps, axis=0)

        pts += rng.normal(0.0, 0.004, size=pts.shape)
        negatives.append(extract_motion_features(pts.astype(np.float32)))

    return negatives


def load_motion_dataset(
    dataset_dir: str = DATASET_DIR,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict[str, int]]:
    """Load J and Z motion datasets and add balanced 'OTHER' negative examples."""
    all_x: List[np.ndarray] = []
    all_y: List[str] = []
    counts: Dict[str, int] = {}

    for letter in MOTION_LETTERS:
        csv_path = os.path.join(dataset_dir, f"{letter}.csv")
        x_rows, y_rows = load_csv_features(csv_path, MOTION_FEATURE_COUNT)
        counts[letter] = len(x_rows)
        all_x.extend(x_rows)
        all_y.extend(y_rows)

    if not all_x:
        return None, None, counts

    # Add negative 'OTHER' trajectories matching the average J/Z sample count.
    avg_count = max(40, int(np.mean([c for c in counts.values() if c > 0])))
    neg_rows = _generate_negative_motion_samples(avg_count)
    all_x.extend(neg_rows)
    all_y.extend(["OTHER"] * len(neg_rows))

    return np.vstack(all_x).astype(np.float32), np.array(all_y), counts


# ---------------------------------------------------------------------------
# Classifier Construction & Training
# ---------------------------------------------------------------------------
def build_classifier_pipeline(classifier_type: str = "svm") -> Pipeline:
    """Create a Scikit-learn preprocessing + classification pipeline."""
    if classifier_type == "rf":
        clf = RandomForestClassifier(
            n_estimators=220,
            max_depth=24,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
    else:
        # Calibrated RBF SVM creates smooth decision boundaries and avoids
        # Scikit-learn 1.9+ deprecation warnings from SVC(probability=True).
        clf = CalibratedClassifierCV(
            SVC(kernel="rbf", C=6.0, gamma="scale", random_state=42),
            cv=3,
            ensemble=False,
        )
    return Pipeline([("scaler", StandardScaler()), ("classifier", clf)])


def train_and_save_model(
    dataset_dir: str = DATASET_DIR,
    model_path: str = MODEL_PATH,
    classifier_type: str = "svm",
) -> dict:
    """Train both static and motion ASL classifiers and save model.pkl."""
    print("\n============================================================")
    print("   Sign Language Recognition (ASL A-Z) - Model Training")
    print("============================================================\n")

    # 1. Load and validate static alphabet dataset
    x_static, y_static, static_counts = load_static_dataset(dataset_dir)
    unique_static = sorted(set(y_static.tolist()))
    missing_static = [ch for ch in STATIC_LETTERS if static_counts.get(ch, 0) == 0]

    if len(unique_static) < 2:
        raise ValueError(
            "Need at least 2 distinct static letters in dataset/ to train a classifier."
        )
    if missing_static:
        print(f"[WARNING] Missing static training data for: {', '.join(missing_static)}")

    print(
        f"[INFO] Loaded {len(x_static)} static samples across "
        f"{len(unique_static)} letters (features per sample: {x_static.shape[1]})."
    )

    x_train, x_test, y_train, y_test = train_test_split(
        x_static,
        y_static,
        test_size=0.2,
        random_state=42,
        stratify=y_static,
    )

    print(f"[INFO] Training static ASL classifier ({classifier_type.upper()})...")
    static_pipeline = build_classifier_pipeline(classifier_type)
    static_pipeline.fit(x_train, y_train)

    y_pred = static_pipeline.predict(x_test)
    static_acc = float(accuracy_score(y_test, y_pred))
    print(f"[RESULT] Static validation accuracy (held-out 20% split): {static_acc * 100:.2f}%")
    print("\nPer-letter validation report (static A-I, K-Y):")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Refit on full static dataset so the saved model uses all available samples.
    static_pipeline.fit(x_static, y_static)

    # 2. Load and train motion classifier for J and Z
    x_motion, y_motion, motion_counts = load_motion_dataset(dataset_dir)
    motion_pipeline = None
    motion_acc: Optional[float] = None
    motion_labels: List[str] = []

    if x_motion is not None and y_motion is not None and len(set(y_motion.tolist())) >= 2:
        print(
            f"[INFO] Loaded {len(x_motion)} motion samples "
            f"(J={motion_counts.get('J', 0)}, Z={motion_counts.get('Z', 0)}, + OTHER negatives)."
        )
        xm_train, xm_test, ym_train, ym_test = train_test_split(
            x_motion,
            y_motion,
            test_size=0.2,
            random_state=42,
            stratify=y_motion,
        )
        motion_pipeline = build_classifier_pipeline("rf")
        motion_pipeline.fit(xm_train, ym_train)
        ym_pred = motion_pipeline.predict(xm_test)
        motion_acc = float(accuracy_score(ym_test, ym_pred))
        print(f"[RESULT] Motion validation accuracy (J/Z/OTHER): {motion_acc * 100:.2f}%\n")

        # Refit on full motion dataset
        motion_pipeline.fit(x_motion, y_motion)
        motion_labels = sorted(set(y_motion.tolist()))
    else:
        print(
            "[WARNING] No J/Z motion CSV samples found in dataset/. "
            "Motion tracking will rely on geometric trajectory verification only."
        )

    # 3. Bundle and save to model.pkl
    all_counts = {**static_counts, **motion_counts}
    bundle = {
        "static_model": static_pipeline,
        "motion_model": motion_pipeline,
        "static_labels": unique_static,
        "motion_labels": motion_labels,
        "static_feature_count": STATIC_FEATURE_COUNT,
        "motion_feature_count": MOTION_FEATURE_COUNT,
        "classifier_type": classifier_type,
        "static_validation_accuracy": static_acc,
        "motion_validation_accuracy": motion_acc,
        "sample_counts": all_counts,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    save_model_bundle(bundle, model_path)

    print(f"[DONE] Saved trained model bundle to: {model_path}")
    print(
        "[NOTE] Validation accuracy reflects performance on the saved dataset split. "
        "Real-world webcam accuracy depends on lighting, camera angle, and hand shape; "
        "record personal webcam samples with collect_data.py for best results.\n"
    )
    return bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Scikit-learn ASL Alphabet (A-Z) classifiers and save model.pkl."
    )
    parser.add_argument(
        "--classifier",
        choices=("svm", "rf"),
        default="svm",
        help="Classifier algorithm for static letters: 'svm' (RBF SVM) or 'rf' (Random Forest).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DATASET_DIR,
        help="Path to dataset directory containing A.csv - Z.csv.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=MODEL_PATH,
        help="Output path for trained pickle model (default: model.pkl).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        train_and_save_model(
            dataset_dir=args.dataset_dir,
            model_path=args.output,
            classifier_type=args.classifier,
        )
    except Exception as exc:
        print(f"\n[ERROR] Training failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
