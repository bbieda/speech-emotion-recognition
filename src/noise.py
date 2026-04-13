"""
noise.py
--------
Additive White Gaussian Noise (AWGN) injection at a specified
Signal-to-Noise Ratio (SNR) in decibels.

SNR (dB) = 10 · log10 ( P_signal / P_noise )

Rearranging:
    P_noise  = P_signal / 10^(SNR/10)
    σ_noise  = sqrt(P_noise)            (for zero-mean Gaussian noise)

We use RMS (root-mean-square) power, which is the standard convention
for measuring noise in audio signals.
"""

from __future__ import annotations

import numpy as np
from typing import List


def add_awgn(waveform: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Add white Gaussian noise to *waveform* at *snr_db* dB.

    Parameters
    ----------
    waveform : np.ndarray  shape (T,)
        Clean mono audio signal (float32 or float64).
    snr_db   : float
        Target signal-to-noise ratio in dB.
        Pass np.inf to return the original waveform unchanged.
    rng      : np.random.Generator, optional
        For reproducibility. Uses numpy default if None.

    Returns
    -------
    np.ndarray  same shape as *waveform*
        Noise-degraded waveform clipped to [-1, 1].
    """
    if np.isinf(snr_db):
        return waveform.copy()

    if rng is None:
        rng = np.random.default_rng()

    # Signal power (RMS²)
    signal_power = np.mean(waveform ** 2)

    if signal_power == 0.0:
        # Silent clip – add noise at unit power
        signal_power = 1.0

    # Desired noise power
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))

    # Draw noise with the correct standard deviation
    noise = rng.normal(0.0, np.sqrt(noise_power), size=waveform.shape)

    noisy = waveform + noise.astype(waveform.dtype)

    # Clip to valid float range to avoid artefacts downstream
    return np.clip(noisy, -1.0, 1.0)


def degrade_waveforms(
    waveforms: List[np.ndarray],
    snr_db: float,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Apply AWGN at *snr_db* to every waveform in the list.

    Each waveform gets its own seeded RNG (derived from *seed* + index)
    so that results are fully reproducible regardless of list length or order.

    Parameters
    ----------
    waveforms : list of np.ndarray
    snr_db    : float   Target SNR in dB (np.inf = clean).
    seed      : int     Base random seed.

    Returns
    -------
    list of np.ndarray  — same shapes as input
    """
    degraded = []
    for i, w in enumerate(waveforms):
        rng = np.random.default_rng(seed + i)
        degraded.append(add_awgn(w, snr_db, rng=rng))
    return degraded


# ── SNR sweep definition ──────────────────────────────────────────────────────
# The SNR values used in the experiment.  np.inf represents the clean baseline.
SNR_LEVELS_DB = [np.inf, 30, 20, 15, 10, 5, 0]
