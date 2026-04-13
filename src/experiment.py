"""
experiment.py
-------------
Orchestrates the full noise-degradation sweep.

Pipeline
--------
1.  Load all RAVDESS paths + labels.
2.  Extract MFCC features from every file (clean).
3.  Stratified 80/20 split.
4.  Train Random Forest on clean training features.
5.  For each SNR level:
    a. Degrade test waveforms with AWGN at that SNR.
    b. Re-extract MFCC features from noisy waveforms.
    c. Evaluate classifier on noisy test features.
6.  Collect results, print summary table, save CSV.
"""

from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

from .data_loader import load_ravdess, label_distribution
from .features import (
    SAMPLE_RATE,
    N_MFCC,
    extract_features_from_paths,
    extract_features_from_waveforms,
    load_waveform,
)
from .noise import degrade_waveforms, SNR_LEVELS_DB
from .model import (
    stratified_split,
    train_random_forest,
    evaluate,
    results_to_dataframe,
)


def run_experiment(data_dir: str, results_dir: str = "results") -> pd.DataFrame:
    """
    Run the full SER noise-degradation experiment.

    Parameters
    ----------
    data_dir    : str   Path to RAVDESS root (contains Actor_XX/ subdirs).
    results_dir : str   Directory where CSV and figures are saved.

    Returns
    -------
    pd.DataFrame  Tidy results table (snr_db × emotion × accuracy).
    """
    os.makedirs(results_dir, exist_ok=True)
    t0 = time.time()

    # ── 1. Load dataset ───────────────────────────────────────────────────────
    paths, labels = load_ravdess(data_dir)
    dist = label_distribution(labels)
    print("[experiment] Label distribution:", dist)

    # ── 2. Extract clean MFCC features for all files ──────────────────────────
    print("[experiment] Extracting clean MFCC features …")
    X_all = extract_features_from_paths(
        paths, sr=SAMPLE_RATE, n_mfcc=N_MFCC, desc="Clean MFCCs"
    )

    # ── 3. Stratified split ───────────────────────────────────────────────────
    X_train, X_test_clean, y_train, y_test, train_idx, test_idx = stratified_split(
        X_all, labels
    )
    print(
        f"[experiment] Split: {len(X_train)} train / {len(X_test_clean)} test "
        f"(ratio {len(X_test_clean)/len(X_all):.0%})"
    )

    # ── 4. Load raw test waveforms (needed for noise injection) ───────────────
    print("[experiment] Loading raw test waveforms for noise injection …")
    test_paths = [paths[i] for i in test_idx]
    test_waveforms = [
        load_waveform(p, sr=SAMPLE_RATE)
        for p in tqdm(test_paths, desc="Loading waveforms", unit="file")
    ]

    # ── 5. Train classifier on clean features ─────────────────────────────────
    clf = train_random_forest(X_train, y_train)

    # ── 6. Evaluate across SNR levels ─────────────────────────────────────────
    results_per_snr = []
    print(f"\n[experiment] Running noise sweep over SNR levels: {SNR_LEVELS_DB} dB\n")

    for snr in SNR_LEVELS_DB:
        snr_label = "∞ (clean)" if np.isinf(snr) else f"{int(snr):3d} dB"

        # 6a. Degrade waveforms
        noisy_waveforms = degrade_waveforms(test_waveforms, snr_db=snr, seed=42)

        # 6b. Re-extract MFCC features from noisy waveforms
        X_test_noisy = extract_features_from_waveforms(
            noisy_waveforms, sr=SAMPLE_RATE, n_mfcc=N_MFCC
        )

        # 6c. Evaluate
        res = evaluate(clf, X_test_noisy, y_test)
        results_per_snr.append(res)

        print(
            f"  SNR {snr_label:12s} → overall accuracy: {res['overall_accuracy']:.3f}"
        )
        for emotion, acc in sorted(res["per_class_accuracy"].items()):
            print(f"      {emotion:<12s}: {acc:.3f}")
        print()

    # ── 7. Save detailed classification report for clean baseline ─────────────
    report_path = os.path.join(results_dir, "clean_classification_report.txt")
    with open(report_path, "w") as f:
        f.write("=== Clean Baseline Classification Report ===\n\n")
        f.write(results_per_snr[0]["report"])
    print(f"[experiment] Clean report saved → {report_path}")

    # ── 8. Save tidy results DataFrame ────────────────────────────────────────
    df = results_to_dataframe(SNR_LEVELS_DB, results_per_snr)
    csv_path = os.path.join(results_dir, "snr_accuracy_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[experiment] Results CSV saved → {csv_path}")

    elapsed = time.time() - t0
    print(f"\n[experiment] Done in {elapsed:.1f} s")

    return df, results_per_snr
