"""
model.py
--------
Random Forest classifier training and evaluation for SER.

Design choices that match the abstract:
  • Stratified 80 / 20 train-test split (preserves class proportions).
  • Classifier is trained ONCE on clean features and never retrained.
  • Evaluation is performed on noise-degraded test features at each SNR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from typing import List, Tuple, Dict


# ── constants ─────────────────────────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators=200,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1,
)
TEST_SIZE = 0.20
RANDOM_STATE = 42


# ── splitting ─────────────────────────────────────────────────────────────────

def stratified_split(
    features: np.ndarray,
    labels: List[str],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (X_train, X_test, y_train, y_test) with string labels.
    Indices are also returned so the caller can slice raw waveforms.
    """
    le = LabelEncoder()
    y = le.fit_transform(labels)

    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(sss.split(features, y))

    X_train = features[train_idx]
    X_test = features[test_idx]
    y_train = np.array(labels)[train_idx]
    y_test = np.array(labels)[test_idx]

    return X_train, X_test, y_train, y_test, train_idx, test_idx


# ── training ──────────────────────────────────────────────────────────────────

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestClassifier:
    """Fit and return a Random Forest on clean training features."""
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)
    print(f"[model] Trained RF on {len(X_train)} samples "
          f"({len(np.unique(y_train))} classes).")
    return clf


# ── evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    """
    Evaluate *clf* on *X_test* / *y_test*.

    Returns
    -------
    dict with keys:
        overall_accuracy  : float
        per_class_accuracy: dict {emotion: accuracy}
        confusion_matrix  : np.ndarray
        classes           : list of class names (sorted)
        report            : str  (full sklearn classification report)
    """
    y_pred = clf.predict(X_test)
    classes = sorted(np.unique(y_test).tolist())

    overall_acc = accuracy_score(y_test, y_pred)

    # Per-class accuracy = diagonal of confusion matrix / row sums
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    per_class_acc = {}
    for i, cls in enumerate(classes):
        row_sum = cm[i].sum()
        per_class_acc[cls] = float(cm[i, i] / row_sum) if row_sum > 0 else 0.0

    report = classification_report(y_test, y_pred, labels=classes, zero_division=0)

    return {
        "overall_accuracy": overall_acc,
        "per_class_accuracy": per_class_acc,
        "confusion_matrix": cm,
        "classes": classes,
        "report": report,
    }


def results_to_dataframe(
    snr_levels: List[float],
    results_per_snr: List[Dict],
) -> pd.DataFrame:
    """
    Convert a list of per-SNR evaluation dicts into a tidy DataFrame.

    Columns: snr_db, emotion, accuracy
    Plus an 'overall' row per SNR level.
    """
    rows = []
    for snr, res in zip(snr_levels, results_per_snr):
        snr_label = "clean" if np.isinf(snr) else str(int(snr))
        # per-class rows
        for emotion, acc in res["per_class_accuracy"].items():
            rows.append({"snr_db": snr_label, "emotion": emotion, "accuracy": acc})
        # overall row
        rows.append(
            {
                "snr_db": snr_label,
                "emotion": "OVERALL",
                "accuracy": res["overall_accuracy"],
            }
        )
    return pd.DataFrame(rows)
