# MFCC-Based Speech Emotion Recognition (SER)

A controlled noise-degradation study on the RAVDESS corpus, investigating how additive white Gaussian noise at varying SNR levels degrades per-class emotion classification accuracy using MFCC features and a Random Forest classifier.

---

## Project Structure

```
ser_project/
├── data/
│   └── ravdess/          ← Place RAVDESS audio files here (see below)
├── src/
│   ├── data_loader.py    ← RAVDESS filename parser & dataset builder
│   ├── features.py       ← MFCC extraction (librosa)
│   ├── noise.py          ← White Gaussian noise injection at target SNR
│   ├── model.py          ← Random Forest training & evaluation
│   ├── experiment.py     ← Full noise-degradation sweep pipeline
│   └── plots.py          ← Result visualisation (matplotlib)
├── results/              ← Saved figures and CSV reports
├── main.py               ← Entry point
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download RAVDESS

Download the **Audio_Speech_Actors_01-24.zip** (or individual actor ZIPs) from:
https://zenodo.org/record/1188976

Extract so that the audio files live at:
```
data/ravdess/Actor_01/03-01-01-01-01-01-01.wav
data/ravdess/Actor_02/...
...
```

### 3. Run

```bash
python main.py
```

Results (figures + CSV) are written to `results/`.

---

## RAVDESS Filename Convention

`03-01-06-01-02-01-12.wav`

| Position | Code | Meaning                    |
|----------|------|----------------------------|
| 1        | 03   | Modality (03 = audio-only) |
| 2        | 01   | Vocal channel (speech)     |
| 3        | 06   | **Emotion** (see table)    |
| 4        | 01   | Emotional intensity        |
| 5        | 02   | Statement                  |
| 6        | 01   | Repetition                 |
| 7        | 12   | Actor                      |

**Emotion codes:** 01=neutral, 02=calm, 03=happy, 04=sad, 05=angry, 06=fearful, 07=disgust, 08=surprised

---

## Experiment Design

- **Training set:** clean audio only (no noise augmentation)
- **Test set:** degraded with AWGN at SNR ∈ {∞ (clean), 30, 20, 15, 10, 5, 0} dB
- **Features:** 40 MFCC coefficients, mean-pooled over time → 40-dim vector
- **Classifier:** Random Forest (n_estimators=200, stratified 80/20 split)
- **Metric:** per-class accuracy, overall accuracy, confusion matrix

---

## Hypothesis

Emotions with low-energy, narrow-bandwidth spectral patterns (**sadness**, **neutral**) will degrade faster than high-energy broadband emotions (**anger**, **fear**), because their MFCC fingerprint overlaps more readily with the noise floor.
