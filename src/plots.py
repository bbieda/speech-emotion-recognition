"""
plots.py
--------
Visualisation utilities for the SER noise-degradation experiment.

Figures produced
----------------
1. overall_accuracy_vs_snr.png   – line chart of overall accuracy vs SNR
2. per_class_accuracy_vs_snr.png – line chart per emotion vs SNR
3. clean_confusion_matrix.png    – confusion matrix at clean baseline
4. robustness_heatmap.png        – heatmap (emotion × SNR level)
5. degradation_delta.png         – drop in accuracy from clean baseline per class
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from .noise import SNR_LEVELS_DB

# ── aesthetics ────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
PALETTE = sns.color_palette("tab10", 8)

# Human-readable x-axis labels
SNR_TICK_LABELS = ["∞\n(clean)" if np.isinf(s) else str(int(s)) for s in SNR_LEVELS_DB]


def _snr_x_values(snr_levels: list) -> list:
    """Replace np.inf with a sentinel value for plotting on a linear axis."""
    sentinel = max(s for s in snr_levels if not np.isinf(s)) + 10  # e.g. 40
    return [sentinel if np.isinf(s) else s for s in snr_levels]


def plot_overall_accuracy(df: pd.DataFrame, save_dir: str) -> str:
    """Line plot of overall accuracy vs SNR."""
    overall = df[df["emotion"] == "OVERALL"].copy()
    # Reconstruct numeric SNR for sorting
    snr_order = ["clean"] + [str(int(s)) for s in sorted(
        [s for s in SNR_LEVELS_DB if not np.isinf(s)], reverse=True)]
    overall["snr_order"] = overall["snr_db"].map(
        {label: i for i, label in enumerate(snr_order)}
    )
    overall = overall.sort_values("snr_order")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        range(len(overall)),
        overall["accuracy"].values,
        marker="o",
        color=PALETTE[0],
        linewidth=2,
        markersize=7,
        label="Overall accuracy",
    )
    ax.set_xticks(range(len(SNR_TICK_LABELS)))
    ax.set_xticklabels(SNR_TICK_LABELS)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_title("Overall SER Accuracy vs. SNR (AWGN)")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(save_dir, "overall_accuracy_vs_snr.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


def plot_per_class_accuracy(df: pd.DataFrame, save_dir: str) -> str:
    """One line per emotion across SNR levels."""
    emotions = sorted(df[df["emotion"] != "OVERALL"]["emotion"].unique())
    snr_order = ["clean"] + [str(int(s)) for s in sorted(
        [s for s in SNR_LEVELS_DB if not np.isinf(s)], reverse=True)]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, emotion in enumerate(emotions):
        sub = df[df["emotion"] == emotion].copy()
        sub["snr_order"] = sub["snr_db"].map(
            {label: j for j, label in enumerate(snr_order)}
        )
        sub = sub.sort_values("snr_order")
        ax.plot(
            range(len(sub)),
            sub["accuracy"].values,
            marker="o",
            color=PALETTE[i % len(PALETTE)],
            linewidth=1.8,
            markersize=5,
            label=emotion,
        )

    ax.set_xticks(range(len(SNR_TICK_LABELS)))
    ax.set_xticklabels(SNR_TICK_LABELS)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.05, 1.10)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_title("Per-Class SER Accuracy vs. SNR (AWGN)")
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    fig.tight_layout()
    path = os.path.join(save_dir, "per_class_accuracy_vs_snr.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


def plot_confusion_matrix(results_per_snr: list, save_dir: str, snr_idx: int = 0) -> str:
    """Confusion matrix for a chosen SNR level (default: clean baseline)."""
    res = results_per_snr[snr_idx]
    cm = res["confusion_matrix"]
    classes = res["classes"]
    snr_label = SNR_TICK_LABELS[snr_idx].replace("\n", " ")

    # Normalise by row (true counts)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        xticklabels=classes,
        yticklabels=classes,
        cmap="Blues",
        ax=ax,
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — SNR {snr_label}")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    path = os.path.join(save_dir, "clean_confusion_matrix.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


def plot_robustness_heatmap(df: pd.DataFrame, save_dir: str) -> str:
    """Heatmap: rows = emotions, columns = SNR levels."""
    emotions = sorted(df[df["emotion"] != "OVERALL"]["emotion"].unique())
    snr_cols = ["clean"] + [str(int(s)) for s in sorted(
        [s for s in SNR_LEVELS_DB if not np.isinf(s)], reverse=True)]

    matrix = []
    for emotion in emotions:
        row = []
        for snr in snr_cols:
            val = df[(df["emotion"] == emotion) & (df["snr_db"] == snr)]["accuracy"]
            row.append(float(val.values[0]) if len(val) else np.nan)
        matrix.append(row)

    heatmap_df = pd.DataFrame(matrix, index=emotions, columns=snr_cols)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(
        heatmap_df,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        ax=ax,
        linewidths=0.4,
        linecolor="white",
    )
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Emotion")
    ax.set_title("Per-Class Accuracy Robustness Heatmap (Emotion × SNR)")
    fig.tight_layout()
    path = os.path.join(save_dir, "robustness_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


def plot_degradation_delta(df: pd.DataFrame, save_dir: str) -> str:
    """
    Bar chart: drop in per-class accuracy from clean baseline to worst SNR (0 dB).
    Highlights the most vulnerable emotion categories.
    """
    emotions = sorted(df[df["emotion"] != "OVERALL"]["emotion"].unique())

    clean_acc = {}
    worst_acc = {}
    for emotion in emotions:
        sub = df[df["emotion"] == emotion]
        clean_val = sub[sub["snr_db"] == "clean"]["accuracy"]
        worst_val = sub[sub["snr_db"] == "0"]["accuracy"]
        if len(clean_val) and len(worst_val):
            clean_acc[emotion] = float(clean_val.values[0])
            worst_acc[emotion] = float(worst_val.values[0])

    emotions_sorted = sorted(clean_acc.keys(), key=lambda e: clean_acc[e] - worst_acc[e], reverse=True)
    deltas = [clean_acc[e] - worst_acc[e] for e in emotions_sorted]
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(emotions_sorted))]

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(emotions_sorted, deltas, color=colors, edgecolor="white", linewidth=0.8)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Accuracy drop (clean → 0 dB SNR)")
    ax.set_title("Per-Class Accuracy Degradation: Clean Baseline → 0 dB SNR")
    ax.set_ylim(0, max(deltas) * 1.25 + 0.05)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    fig.tight_layout()
    path = os.path.join(save_dir, "degradation_delta.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plots] Saved → {path}")
    return path


def generate_all_plots(df: pd.DataFrame, results_per_snr: list, save_dir: str) -> None:
    """Generate and save all figures."""
    os.makedirs(save_dir, exist_ok=True)
    plot_overall_accuracy(df, save_dir)
    plot_per_class_accuracy(df, save_dir)
    plot_confusion_matrix(results_per_snr, save_dir, snr_idx=0)   # clean
    plot_robustness_heatmap(df, save_dir)
    plot_degradation_delta(df, save_dir)
    print(f"[plots] All figures saved to '{save_dir}'")
