"""
Gradio web app for gait-based Parkinson's disease classification.
Runs locally or on Hugging Face Spaces.

Upload a PhysioNet-format gait file (.txt, space-separated, ≥18 columns)
or a single-column CSV/TXT with raw force values.
"""

import io
import os
import pickle
import tempfile

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from model import (
    extract_features,
    FEATURE_DESCRIPTIONS,
    FEATURE_NAMES,
    features_to_vector,
    load_signal_from_array,
    load_signal_from_file,
    predict,
    preprocess,
)

MODEL_PATH = os.environ.get("MODEL_PATH", "model.pkl")

# ── load model ─────────────────────────────────────────────────────────────────

def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'. "
            "Run `python train.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

try:
    _payload = _load_model()
    _model   = _payload["model"]
    MODEL_INFO = (
        f"Model: **{_payload['model_name']}** | "
        f"Train CV AUC: {_payload['train_auc']:.3f} | "
        f"Test AUC: {_payload['test_auc']:.3f}"
    )
except FileNotFoundError as e:
    _model     = None
    MODEL_INFO = f"⚠️ {e}"


# ── signal parsing ─────────────────────────────────────────────────────────────

def _parse_uploaded_file(path: str) -> np.ndarray:
    """
    Accept either:
    - PhysioNet format: space-separated, ≥18 columns → uses column 17
    - Single-column file: treated as raw force values directly
    """
    data = np.loadtxt(path)
    if data.ndim == 1:
        return data
    if data.shape[1] >= 18:
        return data[:, 17]
    # Fallback: first column
    return data[:, 0]


# ── plot helpers ───────────────────────────────────────────────────────────────

def _make_contribution_chart(contributions: dict, label: str) -> plt.Figure:
    names  = list(contributions.keys())
    scores = [contributions[n] for n in names]
    labels = [FEATURE_DESCRIPTIONS.get(n, n) for n in names]

    order  = np.argsort(np.abs(scores))[::-1]
    scores = [scores[i] for i in order]
    labels = [labels[i] for i in order]

    colors = ["#e05252" if s > 0 else "#5294e0" for s in scores]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(labels, scores, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Contribution to prediction")
    ax.set_title(f"Feature contributions — predicted: {label}")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def _make_signal_plot(raw: np.ndarray, processed: np.ndarray) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    t = np.arange(len(raw)) / 100.0

    axes[0].plot(t, raw, linewidth=0.6, color="#888")
    axes[0].set_ylabel("Raw force")
    axes[0].set_title("Gait signal")

    axes[1].plot(t[:len(processed)], processed, linewidth=0.6, color="#3a8fbf")
    axes[1].set_ylabel("Processed")
    axes[1].set_xlabel("Time (s)")

    fig.tight_layout()
    return fig


# ── main prediction function ───────────────────────────────────────────────────

def run_prediction(file_obj):
    if _model is None:
        return "Model not loaded — see status above.", None, None, None

    if file_obj is None:
        return "Please upload a file.", None, None, None

    try:
        raw = _parse_uploaded_file(file_obj.name)
    except Exception as e:
        return f"Could not parse file: {e}", None, None, None

    if len(raw) < 50:
        return "Signal too short — need at least 50 samples.", None, None, None

    processed   = preprocess(raw)
    feat        = extract_features(processed)
    feat_vec    = features_to_vector(feat)

    label, confidence, contributions = predict(_model, feat_vec)

    # ── summary text ──────────────────────────────────────────────────────────
    top3 = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    top3_str = ", ".join(
        f"{FEATURE_DESCRIPTIONS.get(k, k)} ({'+' if v > 0 else ''}{v:.3f})"
        for k, v in top3
    )

    verdict = "🟢 Control" if label == "Control" else "🔴 Patient (Parkinson's)"
    summary = (
        f"**Prediction:** {verdict}\n\n"
        f"**Confidence:** {confidence * 100:.1f}%\n\n"
        f"**Top driving features:** {top3_str}"
    )

    feat_df = pd.DataFrame([
        {
            "Feature": FEATURE_DESCRIPTIONS.get(k, k),
            "Value": round(feat[k], 5),
            "Contribution": round(contributions[k], 5),
        }
        for k in FEATURE_NAMES
    ]).sort_values("Contribution", key=np.abs, ascending=False).reset_index(drop=True)

    fig_contrib = _make_contribution_chart(contributions, label)
    fig_signal  = _make_signal_plot(raw, processed)

    return summary, feat_df, fig_contrib, fig_signal


# ── Gradio UI ──────────────────────────────────────────────────────────────────

with gr.Blocks(title="Gait Parkinson's Classifier", theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
# Gait-Based Parkinson's Disease Classifier

Upload a gait recording file from the
[PhysioNet GaitPDB dataset](https://physionet.org/content/gaitpdb/1.0.0/)
(space-separated `.txt`, ≥18 columns) **or** a single-column file of raw
vertical ground-reaction force values sampled at 100 Hz.

The model extracts 10 signal features and predicts **Control** vs **Parkinson's**,
with a confidence score and an explanation of which gait features drove the result.
""")

    gr.Markdown(MODEL_INFO)

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload gait file (.txt or .csv)",
                file_types=[".txt", ".csv"],
            )
            run_btn = gr.Button("Analyse", variant="primary")

        with gr.Column(scale=2):
            summary_out  = gr.Markdown(label="Result")

    with gr.Row():
        signal_plot  = gr.Plot(label="Signal (raw & processed)")
        contrib_plot = gr.Plot(label="Feature contributions")

    feat_table = gr.Dataframe(
        label="Extracted features",
        headers=["Feature", "Value", "Contribution"],
        interactive=False,
    )

    run_btn.click(
        fn=run_prediction,
        inputs=[file_input],
        outputs=[summary_out, feat_table, contrib_plot, signal_plot],
    )

    gr.Markdown("""
---
**Dataset:** Hausdorff JM et al. *Rhythmic auditory stimulation modulates gait variability
in Parkinson's disease.* European Journal of Neuroscience, 2007.
Available via [PhysioNet GaitPDB](https://physionet.org/content/gaitpdb/1.0.0/).

**Disclaimer:** Research demo only. Not for clinical use.
""")

if __name__ == "__main__":
    demo.launch()
