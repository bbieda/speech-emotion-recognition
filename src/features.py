"""
features.py
-----------
MFCC feature extraction using librosa.

For each audio file we:
  1. Load the waveform at a fixed sample rate.
  2. Compute N_MFCC Mel-Frequency Cepstral Coefficients.
  3. Average across time frames → fixed-length (N_MFCC,) vector.

This design deliberately mirrors the abstract: a simple, static MFCC
mean-vector is used so that SNR is the only experimental variable.
"""

from __future__ import annotations

import numpy as np
import librosa
from typing import List

# ── configuration ─────────────────────────────────────────────────────────────
SAMPLE_RATE = 22050   # Hz – librosa default; RAVDESS is 48 kHz, resampled
N_MFCC = 40           # number of cepstral coefficients


def extract_mfcc(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Extract a mean-pooled MFCC feature vector from a waveform array.

    Parameters
    ----------
    waveform : np.ndarray  shape (T,)
        Audio samples (float32, mono).
    sr       : int
        Sample rate of *waveform*.
    n_mfcc   : int
        Number of MFCC coefficients.

    Returns
    -------
    np.ndarray  shape (n_mfcc,)
        Time-averaged MFCC vector.
    """
    mfcc = librosa.feature.mfcc(y=waveform, sr=sr, n_mfcc=n_mfcc)  # (n_mfcc, T)
    return np.mean(mfcc, axis=1)                                     # (n_mfcc,)


def load_waveform(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load a .wav file and return a mono float32 waveform."""
    waveform, _ = librosa.load(path, sr=sr, mono=True)
    return waveform


def extract_features_from_paths(
    paths: List[str],
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    desc: str = "Extracting MFCCs",
) -> np.ndarray:
    """
    Batch-extract MFCC features for a list of file paths.

    Returns
    -------
    np.ndarray  shape (N, n_mfcc)
    """
    from tqdm import tqdm

    features = []
    for path in tqdm(paths, desc=desc, unit="file"):
        waveform = load_waveform(path, sr=sr)
        feat = extract_mfcc(waveform, sr=sr, n_mfcc=n_mfcc)
        features.append(feat)
    return np.array(features, dtype=np.float32)


def extract_features_from_waveforms(
    waveforms: List[np.ndarray],
    sr: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """
    Batch-extract MFCC features from pre-loaded waveform arrays.
    Used during the noise-degradation sweep to avoid repeated disk I/O.

    Returns
    -------
    np.ndarray  shape (N, n_mfcc)
    """
    features = [extract_mfcc(w, sr=sr, n_mfcc=n_mfcc) for w in waveforms]
    return np.array(features, dtype=np.float32)
