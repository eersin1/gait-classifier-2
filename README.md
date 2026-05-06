---
title: Gait Parkinson's Classifier
emoji: 🚶
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: "4.0.0"
app_file: app.py
pinned: false
license: mit
---

# Gait-Based Parkinson's Disease Classifier

A machine learning demo that classifies gait recordings as **healthy control** or
**Parkinson's disease** from ground-reaction force signals.

## Dataset

[PhysioNet GaitPDB](https://physionet.org/content/gaitpdb/1.0.0/) — 32 controls, 55 patients.

## How to use

Upload a `.txt` file from the PhysioNet GaitPDB dataset (space-separated, ≥18 columns).
The app will:

1. Extract the left total force channel (column 18)
2. Bandpass filter and normalise the signal
3. Extract 10 gait features (stride frequency, force variability, spectral power, etc.)
4. Classify with a trained ML model
5. Return: **prediction**, **confidence score**, and a **feature contribution chart**

## Local setup

```bash
pip install -r requirements.txt

# Download data and train model (takes ~5 min)
python train.py

# Launch app
python app.py
```

## Model

Three classifiers are tuned (Logistic Regression, SVM-RBF, Random Forest) via 5-fold
subject-stratified cross-validation. The best by CV AUC is selected and evaluated on
a held-out 30% subject-disjoint test set.

## Disclaimer

Research demo only. Not for clinical use.
