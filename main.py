"""
main.py
-------
Entry point for the MFCC-Based Speech Emotion Recognition project.

Interactive menu
----------------
    [1] Noise-degradation study  - batch evaluation on RAVDESS recordings with AWGN at multiple SNR levels.
    [2] Real-time microphone SER - live emotion classification from mic input.                         
    [q] Quit

Command-line shortcuts (skip the menu)
---------------------------------------
    python main.py --mode study        # run noise-degradation experiment
    python main.py --mode realtime     # start microphone demo
    python main.py --data data/ravdess --results results --no-plots
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


# CLI args

def parse_args():
    parser = argparse.ArgumentParser(
        description="MFCC-Based SER - Noise Study & Real-Time Demo",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["study", "realtime"],
        default=None,
        help=(
            "study    : run the noise-degradation experiment on RAVDESS\n"
            "realtime : start live microphone emotion recognition"
        ),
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
        help="[study mode] Skip figure generation",
    )
    return parser.parse_args()


# menu

BANNER = r"""
  ╔═══════════════════════════════════════════════════════╗
  ║     MFCC-Based Speech Emotion Recognition (SER)       ║
  ╚═══════════════════════════════════════════════════════╝
"""

MENU = """
  What would you like to do?

    [1]  Noise-degradation study
         Evaluate RAVDESS recordings under AWGN at multiple SNR levels.
         Produces accuracy curves, heatmaps and a robustness profile.

    [2]  Real-time microphone demo
         Classify emotions live from your microphone.

    [q]  Quit

  Enter choice: """


def interactive_menu() -> str:
    print(BANNER)
    while True:
        choice = input(MENU).strip().lower()
        if choice in ("1", "2", "q"):
            return choice
        print("  Please enter 1, 2, or q.\n")


# mode handlers

def run_study(data_dir: str, results_dir: str, no_plots: bool) -> None:
    from src.experiment import run_experiment
    from src.plots import generate_all_plots

    print("\n" + "=" * 58)
    print("  Mode: Noise-Degradation Study")
    print(f"  Data    : {data_dir}")
    print(f"  Results : {results_dir}")
    print("=" * 58 + "\n")

    df, results_per_snr = run_experiment(
        data_dir=data_dir,
        results_dir=results_dir,
    )

    if not no_plots:
        print("\n[main] Generating figures ...")
        generate_all_plots(df, results_per_snr, save_dir=results_dir)

    print("\n[main] Study complete.")
    print(f"       Results saved to: {os.path.abspath(results_dir)}/")


def run_realtime_demo(data_dir: str) -> None:
    from src.realtime import run_realtime

    print("\n" + "=" * 58)
    print("  Mode: Real-Time Microphone Demo")
    print(f"  Model trained on: {data_dir}")
    print("=" * 58)
    run_realtime(data_dir=data_dir)


# entry point

def main():
    args = parse_args()

    # Determine mode - CLI flag takes priority over interactive menu
    if args.mode == "study":
        choice = "1"
    elif args.mode == "realtime":
        choice = "2"
    else:
        choice = interactive_menu()

    if choice == "q":
        print("\n  Goodbye!\n")
        sys.exit(0)
    elif choice == "1":
        run_study(args.data, args.results, args.no_plots)
    elif choice == "2":
        run_realtime_demo(args.data)


if __name__ == "__main__":
    main()
