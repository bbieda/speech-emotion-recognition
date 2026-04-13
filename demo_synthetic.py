"""
demo_synthetic.py
-----------------
A self-contained demo that generates synthetic RAVDESS-style .wav files
and runs the full SER noise-degradation pipeline on them.

No RAVDESS download required.  Useful for verifying the installation and
inspecting the output figures before running on real data.

Usage
-----
    python demo_synthetic.py
"""

import os
import sys
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(__file__))

# ── synthetic data generation ─────────────────────────────────────────────────
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}
SR = 22050
DURATION = 2.0       # seconds per clip
N_ACTORS = 6         # synthetic actors (we need ≥ 10 samples/class for a split)
N_CLIPS_PER_ACTOR_EMOTION = 2   # 2 × 6 × 8 = 96 total clips

SYNTH_DIR = os.path.join("data", "ravdess_synthetic")


def _emotion_waveform(emotion_code: str, duration: float, sr: int, rng) -> np.ndarray:
    """
    Generate a simple but spectrally distinctive waveform per emotion.
    Each emotion gets a unique fundamental frequency so MFCC can
    discriminate them reasonably well even in this toy scenario.
    """
    t = np.linspace(0, duration, int(duration * sr), endpoint=False)
    f0_map = {
        "01": 150,   # neutral  – mid freq
        "02": 120,   # calm     – low freq
        "03": 280,   # happy    – high freq
        "04": 100,   # sad      – very low
        "05": 350,   # angry    – very high
        "06": 320,   # fearful  – high, tremolo
        "07": 180,   # disgust  – mid-high
        "08": 400,   # surprised– highest
    }
    f0 = f0_map.get(emotion_code, 200)
    # Fundamental + harmonics with emotion-specific amplitude profile
    amp = np.array([1.0, 0.5, 0.3, 0.15])
    wave = sum(
        amp[i] * np.sin(2 * np.pi * f0 * (i + 1) * t)
        for i in range(4)
    )
    # Add light noise per clip for intra-class variability
    wave += rng.normal(0, 0.03, size=t.shape)
    # Normalise
    wave = wave / np.max(np.abs(wave) + 1e-8) * 0.8
    return wave.astype(np.float32)


def generate_synthetic_ravdess(out_dir: str, seed: int = 0) -> None:
    """Write synthetic RAVDESS-style .wav files to *out_dir*."""
    if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 0:
        print(f"[demo] Synthetic data already exists at '{out_dir}', skipping generation.")
        return

    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    count = 0

    for actor_id in range(1, N_ACTORS + 1):
        actor_dir = os.path.join(out_dir, f"Actor_{actor_id:02d}")
        os.makedirs(actor_dir, exist_ok=True)
        for emo_code in EMOTIONS:
            for rep in range(1, N_CLIPS_PER_ACTOR_EMOTION + 1):
                # 03-01-{emo}-01-01-{rep}-{actor}.wav
                fname = f"03-01-{emo_code}-01-01-{rep:02d}-{actor_id:02d}.wav"
                fpath = os.path.join(actor_dir, fname)
                wave = _emotion_waveform(emo_code, DURATION, SR, rng)
                sf.write(fpath, wave, SR)
                count += 1

    print(f"[demo] Generated {count} synthetic clips in '{out_dir}'")


# ── run pipeline ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  SER Demo — Synthetic Data")
    print("=" * 60)

    # 1. Generate synthetic clips
    generate_synthetic_ravdess(SYNTH_DIR)

    # 2. Run the full experiment
    from src.experiment import run_experiment
    from src.plots import generate_all_plots

    results_dir = os.path.join("results", "synthetic")
    df, results_per_snr = run_experiment(
        data_dir=SYNTH_DIR,
        results_dir=results_dir,
    )

    # 3. Generate figures
    print("\n[demo] Generating figures …")
    generate_all_plots(df, results_per_snr, save_dir=results_dir)

    print(f"\n[demo] Done!  Results and figures are in: {os.path.abspath(results_dir)}/")
    print("\nSample of results table:")
    print(df.pivot_table(index="emotion", columns="snr_db", values="accuracy").to_string())
