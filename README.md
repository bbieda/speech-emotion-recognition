# MFCC-Based Speech Emotion Recognition (SER)

A noise-degradation study on RAVDESS and a real-time microphone demo, both powered by MFCC features and a Random Forest classifier.

---

## Project Structure

```
ser_project/
├── data/
│   └── ravdess/              ← Place RAVDESS audio files here
├── models/
│   └── rf_classifier.pkl     ← Auto-generated model cache (real-time mode)
├── src/
│   ├── data_loader.py        ← RAVDESS filename parser & dataset builder
│   ├── features.py           ← MFCC extraction (librosa)
│   ├── noise.py              ← White Gaussian noise injection at target SNR
│   ├── model.py              ← Random Forest training & evaluation
│   ├── experiment.py         ← Full noise-degradation sweep pipeline
│   ├── realtime.py           ← Live microphone SER engine
│   └── plots.py              ← Result visualisation (matplotlib)
├── results/                  ← Saved figures and CSV reports
├── main.py                   ← Unified entry point (interactive menu)
├── demo_synthetic.py         ← Self-contained test (no RAVDESS needed)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install PortAudio (required for real-time microphone mode)

| Platform | Command |
|----------|---------|
| Ubuntu/Debian | `sudo apt-get install libportaudio2` |
| macOS | `brew install portaudio` |
| Windows | Included automatically in the `sounddevice` wheel |

### 3. Download RAVDESS

Download **Audio_Speech_Actors_01-24.zip** from https://zenodo.org/record/1188976
and extract so files sit at:
```
data/ravdess/Actor_01/03-01-01-01-01-01-01.wav
data/ravdess/Actor_02/...
```

---

## Usage

### Interactive menu (recommended)

```bash
python main.py
```

You will see:

```
  ╔═══════════════════════════════════════════════════════╗
  ║     MFCC-Based Speech Emotion Recognition (SER)       ║
  ╚═══════════════════════════════════════════════════════╝

  What would you like to do?

    [1]  Noise-degradation study
    [2]  Real-time microphone demo
    [q]  Quit
```

### Command-line shortcuts

```bash
# Skip the menu — go straight to the study
python main.py --mode study

# Skip the menu — open the microphone demo
python main.py --mode realtime

# Custom paths / options
python main.py --mode study --data data/ravdess --results results --no-plots
```

### Quick test (no RAVDESS required)

```bash
python demo_synthetic.py
```

---

## Mode 1 — Noise-Degradation Study

Evaluates emotion classification accuracy across SNR levels:
`∞ (clean), 30, 20, 15, 10, 5, 0 dB`

**Output files (in `results/`):**

| File | Description |
|------|-------------|
| `snr_accuracy_results.csv` | Tidy table: emotion × SNR × accuracy |
| `clean_classification_report.txt` | Full sklearn report for clean baseline |
| `overall_accuracy_vs_snr.png` | Line chart of overall accuracy vs SNR |
| `per_class_accuracy_vs_snr.png` | Per-emotion accuracy curves |
| `clean_confusion_matrix.png` | Normalised confusion matrix (clean) |
| `robustness_heatmap.png` | Heatmap: emotion × SNR |
| `degradation_delta.png` | Accuracy drop from clean to 0 dB, per class |

---

## Mode 2 — Real-Time Microphone Demo

- The classifier is trained on all RAVDESS data (no train/test split needed for live inference) and **cached** to `models/rf_classifier.pkl`.  Subsequent launches load the cache instantly.
- Audio is captured in **2-second windows** with a **1-second hop**.
- Each window is processed identically to the training pipeline (40 mean-pooled MFCCs).
- Predictions and per-class confidence scores are printed live as an ASCII bar chart.


---

## Experiment Design

- **Training:** clean audio only (no noise augmentation)
- **Testing:** degraded with AWGN at SNR ∈ {∞, 30, 20, 15, 10, 5, 0} dB
- **Features:** 40 MFCC coefficients, mean-pooled → 40-dim vector
- **Classifier:** Random Forest (n_estimators=200, stratified 80/20 split)
- **Hypothesis:** low-energy emotions (sadness, neutral) degrade faster than high-energy broadband ones (anger, fear)
