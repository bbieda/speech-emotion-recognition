"""
data_loader.py
--------------
Parse RAVDESS filenames and build a flat list of (path, emotion_label) pairs.

RAVDESS filename format (audio-only, speech):
    03-01-{emotion}-{intensity}-{statement}-{repetition}-{actor}.wav

Emotion codes
    01 neutral  02 calm     03 happy   04 sad
    05 angry    06 fearful  07 disgust 08 surprised
"""

import os
import glob
from pathlib import Path
from typing import List, Tuple

# ── label maps ────────────────────────────────────────────────────────────────
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTION_LABELS = list(EMOTION_MAP.values())  # stable ordering for encoding


def parse_filename(path: str) -> str | None:
    """Return emotion string from a RAVDESS filename, or None if not parseable."""
    stem = Path(path).stem          # e.g. '03-01-06-01-02-01-12'
    parts = stem.split("-")
    if len(parts) != 7:
        return None
    modality = parts[0]
    vocal_channel = parts[1]
    # Only keep audio-only (03) speech (01) files
    if modality != "03" or vocal_channel != "01":
        return None
    emotion_code = parts[2]
    return EMOTION_MAP.get(emotion_code)


def load_ravdess(data_dir: str) -> Tuple[List[str], List[str]]:
    """
    Walk *data_dir* recursively and return (paths, labels).

    Parameters
    ----------
    data_dir : str
        Root directory containing RAVDESS Actor_XX sub-folders.

    Returns
    -------
    paths  : list of absolute file paths
    labels : list of emotion strings aligned to paths
    """
    pattern = os.path.join(data_dir, "**", "*.wav")
    all_files = sorted(glob.glob(pattern, recursive=True))

    if not all_files:
        raise FileNotFoundError(
            f"No .wav files found under '{data_dir}'.\n"
            "Please download RAVDESS and place Audio_Speech_Actors_01-24 "
            "inside the data/ravdess/ directory."
        )

    paths, labels = [], []
    skipped = 0
    for fp in all_files:
        emotion = parse_filename(fp)
        if emotion is None:
            skipped += 1
            continue
        paths.append(fp)
        labels.append(emotion)

    print(
        f"[data_loader] Loaded {len(paths)} files "
        f"({skipped} skipped) from '{data_dir}'"
    )
    return paths, labels


def label_distribution(labels: List[str]) -> dict:
    """Return a {emotion: count} dict for reporting."""
    from collections import Counter
    return dict(Counter(labels))
