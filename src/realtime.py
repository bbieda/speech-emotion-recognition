"""
realtime.py
-----------
Real-time Speech Emotion Recognition from a microphone.

How it works
------------
1.  A pre-trained Random Forest classifier (trained on RAVDESS) is loaded
    or trained on-the-fly if no model file exists.
2.  sounddevice records audio in short, non-overlapping windows.
3.  Each window is run through the same MFCC extraction pipeline used during
    training (40 mean-pooled coefficients).
4.  The classifier predicts the emotion; confidence scores are shown via a
    simple ASCII bar chart printed to the terminal.

Dependencies
------------
    pip install sounddevice  (wraps PortAudio - must be installed on the OS)
    On Linux:  sudo apt-get install libportaudio2
    On macOS:  brew install portaudio
    On Windows: PortAudio ships with the sounddevice wheel automatically.
"""

from __future__ import annotations

import os
import sys
import time
import pickle
import threading
import queue
from typing import Optional

import numpy as np

# feature/model imports
from .features import extract_mfcc, SAMPLE_RATE, N_MFCC

# constants
WINDOW_SECONDS = 2.0        # length of each analysis window
STEP_SECONDS   = 1.0        # hop between windows (overlap = WINDOW_SECONDS - STEP_SECONDS)
MODEL_CACHE    = os.path.join("models", "rf_classifier.pkl")

# Emoji map for richer terminal output
EMOTION_EMOJI = {
    "neutral":   "😐",
    "calm":      "😌",
    "happy":     "😄",
    "sad":       "😢",
    "angry":     "😠",
    "fearful":   "😨",
    "disgust":   "🤢",
    "surprised": "😲",
}

# Bar colours (ANSI) - cycle if terminal supports it
ANSI_COLORS = [
    "\033[94m",  # blue
    "\033[92m",  # green
    "\033[93m",  # yellow
    "\033[91m",  # red
    "\033[95m",  # magenta
    "\033[96m",  # cyan
    "\033[90m",  # dark grey
    "\033[97m",  # white
]
ANSI_RESET = "\033[0m"
ANSI_BOLD  = "\033[1m"


# model persistence

def save_model(clf, path: str = MODEL_CACHE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(clf, f)
    print(f"[realtime] Model cached → {path}")


def load_model(path: str = MODEL_CACHE):
    """Load a cached classifier, or return None if not found."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        clf = pickle.load(f)
    print(f"[realtime] Loaded cached model from {path}")
    return clf


def train_and_cache(data_dir: str):
    """
    Train a Random Forest on RAVDESS data and cache it to disk.
    Returns the fitted classifier.
    """
    from .data_loader import load_ravdess
    from .features import extract_features_from_paths
    from .model import train_random_forest

    print("[realtime] Training classifier on RAVDESS data …")
    paths, labels = load_ravdess(data_dir)
    X = extract_features_from_paths(paths, desc="Extracting train features")
    clf = train_random_forest(X, labels)
    save_model(clf)
    return clf


def get_classifier(data_dir: str):
    """Return a ready classifier - from cache if available, else train."""
    clf = load_model()
    if clf is None:
        clf = train_and_cache(data_dir)
    return clf


# terminal display

def _bar(prob: float, width: int = 30, color: str = "") -> str:
    filled = int(round(prob * width))
    return color + "█" * filled + "░" * (width - filled) + ANSI_RESET


def print_prediction(probs: dict, top_emotion: str, elapsed: float) -> None:
    """Pretty-print class probabilities as an ASCII bar chart."""
    # Clear previous block (move cursor up by n_classes + 3 lines)
    n = len(probs)
    sys.stdout.write(f"\033[{n + 3}A\033[J")

    print(f"{ANSI_BOLD}-- Live SER  [{elapsed:.1f}s] --------------------------{ANSI_RESET}")
    for i, (emotion, prob) in enumerate(sorted(probs.items(), key=lambda x: -x[1])):
        emoji = EMOTION_EMOJI.get(emotion, "")
        color = ANSI_COLORS[i % len(ANSI_COLORS)]
        marker = " ◄" if emotion == top_emotion else ""
        print(
            f"  {emoji} {emotion:<10s} {_bar(prob, 28, color)} {prob:5.1%}{marker}"
        )
    print()


def _print_header(classes: list) -> None:
    """Print the initial empty block that will be overwritten each cycle."""
    print(f"{ANSI_BOLD}-- Live SER --------------------------------------------{ANSI_RESET}")
    for emotion in sorted(classes):
        emoji = EMOTION_EMOJI.get(emotion, "")
        print(f"  {emoji} {emotion:<10s} {'░' * 28}  0.0%")
    print()


# audio capture

class MicrophoneStream:
    """
    Continuously captures audio from the default microphone using sounddevice
    and exposes a queue of fixed-length numpy arrays.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        window_seconds: float = WINDOW_SECONDS,
        step_seconds: float = STEP_SECONDS,
    ):
        self.sr = sample_rate
        self.window_samples = int(window_seconds * sample_rate)
        self.step_samples   = int(step_seconds * sample_rate)
        self._buffer = np.zeros(self.window_samples, dtype=np.float32)
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._stream = None
        self._lock = threading.Lock()
        self._write_ptr = 0
        self._filled = False

    def _callback(self, indata, frames, time_info, status):
        """sounddevice callback - runs in a dedicated thread."""
        chunk = indata[:, 0].astype(np.float32)  # take first channel (mono)
        with self._lock:
            for sample in chunk:
                self._buffer[self._write_ptr] = sample
                self._write_ptr += 1
                if self._write_ptr >= self.window_samples:
                    # Snapshot the full window and push to queue
                    snapshot = self._buffer.copy()
                    try:
                        self._q.put_nowait(snapshot)
                    except queue.Full:
                        pass  # drop oldest if consumer is slow
                    # Slide buffer: keep last (window - step) samples
                    keep = self.window_samples - self.step_samples
                    self._buffer[:keep] = self._buffer[self.step_samples:]
                    self._buffer[keep:] = 0.0
                    self._write_ptr = keep

    def start(self):
        import sounddevice as sd
        self._stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            blocksize=512,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()

    def get(self, timeout: float = 5.0) -> Optional[np.ndarray]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None


# main loop

def run_realtime(data_dir: str) -> None:
    """
    Start the real-time SER demo.
    Trains (or loads) the classifier, opens the microphone, and prints
    live emotion predictions until the user presses Ctrl+C.
    """
    # 1. Load / train classifier
    clf = get_classifier(data_dir)
    classes = clf.classes_.tolist()

    print("\n" + "=" * 58)
    print("  Real-Time Speech Emotion Recognition")
    print("  Press Ctrl+C to stop.")
    print("=" * 58)
    print(f"  Emotions : {', '.join(sorted(classes))}")
    print(f"  Window   : {WINDOW_SECONDS}s  |  Step: {STEP_SECONDS}s")
    print(f"  SR       : {SAMPLE_RATE} Hz  |  MFCCs: {N_MFCC}")
    print("=" * 58)
    print("\nOpening microphone …\n")

    # 2. Start microphone stream
    mic = MicrophoneStream(
        sample_rate=SAMPLE_RATE,
        window_seconds=WINDOW_SECONDS,
        step_seconds=STEP_SECONDS,
    )

    try:
        mic.start()
    except Exception as e:
        print(f"\n[ERROR] Could not open microphone: {e}")
        print("Make sure PortAudio is installed:")
        print("  Linux  : sudo apt-get install libportaudio2")
        print("  macOS  : brew install portaudio")
        print("  Windows: sounddevice wheel includes PortAudio automatically")
        return

    print("Listening … (speak clearly into the microphone)\n")
    _print_header(classes)

    start_time = time.time()
    n_predictions = 0

    try:
        while True:
            window = mic.get(timeout=5.0)
            if window is None:
                print("[realtime] No audio received - check microphone.")
                continue

            # 3. Extract features
            feat = extract_mfcc(window, sr=SAMPLE_RATE, n_mfcc=N_MFCC)

            # 4. Predict
            probs_arr = clf.predict_proba([feat])[0]
            probs = {cls: float(p) for cls, p in zip(clf.classes_, probs_arr)}
            top_emotion = max(probs, key=probs.get)

            # 5. Display
            elapsed = time.time() - start_time
            print_prediction(probs, top_emotion, elapsed)
            n_predictions += 1

    except KeyboardInterrupt:
        pass
    finally:
        mic.stop()
        elapsed = time.time() - start_time
        print(f"\n[realtime] Session ended - {n_predictions} predictions in {elapsed:.1f}s")
