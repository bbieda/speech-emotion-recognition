"""
main.py
-------
Entry point for the MFCC-Based Speech Emotion Recognition noise-degradation study.

Usage
-----
    python main.py                         # uses default data_dir and results_dir
    python main.py --data data/ravdess     # custom data directory
    python main.py --results my_results    # custom output directory
    python main.py --no-plots              # skip figure generation
"""

import argparse
import sys
import os

# Ensure the project root is importable when running as a script
sys.path.insert(0, os.path.dirname(__file__))

from src.experiment import run_experiment
from src.plots import generate_all_plots


def parse_args():
    parser = argparse.ArgumentParser(
        description="MFCC-Based SER Noise Degradation Study"
    )
    parser.add_argument(
        "--data",
        default=os.path.join("data", "ravdess"),
        help="Root directory of the RAVDESS dataset (default: data/ravdess)",
    )
    parser.add_argument(
        "--results",
        default="results",
        help="Directory to save results and figures (default: results)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  MFCC-Based Speech Emotion Recognition")
    print("  Noise Degradation Study — RAVDESS Corpus")
    print("=" * 60)
    print(f"  Data directory : {args.data}")
    print(f"  Results dir    : {args.results}")
    print("=" * 60 + "\n")

    # ── Run experiment ────────────────────────────────────────────────────────
    df, results_per_snr = run_experiment(
        data_dir=args.data,
        results_dir=args.results,
    )

    # ── Generate plots ────────────────────────────────────────────────────────
    if not args.no_plots:
        print("\n[main] Generating figures …")
        generate_all_plots(df, results_per_snr, save_dir=args.results)

    print("\n[main] Experiment complete.")
    print(f"       Results saved to: {os.path.abspath(args.results)}/")


if __name__ == "__main__":
    main()
