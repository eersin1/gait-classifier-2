"""
Gait signal processing, feature extraction, and prediction logic.
Data source: PhysioNet GaitPDB (Parkinson's disease gait recordings).
"""

import re
import ssl
import socket
import time
import urllib.request
import os

import numpy as np
from scipy.signal import butter, filtfilt, medfilt

# ── constants ──────────────────────────────────────────────────────────────────
FS = 100.0          # sampling rate (Hz)
EPS = 1e-12
SIGNAL_COL = 17     # left total force column in PhysioNet files

FEATURE_NAMES = [
    "mean", "std", "rms", "ptp", "zcr",
    "dom_freq", "dom_mag", "spec_centroid",
    "bp_0p3_3", "bp_3_6",
]

FEATURE_DESCRIPTIONS = {
    "mean":         "Mean force",
    "std":          "Force variability (std dev)",
    "rms":          "Root mean square force",
    "ptp":          "Peak-to-peak force range",
    "zcr":          "Zero-crossing rate",
    "dom_freq":     "Dominant stride frequency",
    "dom_mag":      "Dominant frequency magnitude",
    "spec_centroid": "Spectral centroid",
    "bp_0p3_3":     "Low-band power (0.3–3 Hz)",
    "bp_3_6":       "High-band power (3–6 Hz)",
}


# ── file loading ───────────────────────────────────────────────────────────────

def load_signal_from_file(path: str) -> np.ndarray:
    """Load raw gait signal (left total force) from a PhysioNet-format text file."""
    data = np.loadtxt(path)
    if data.ndim != 2 or data.size == 0:
        raise ValueError("File is empty or not a valid 2-D signal file.")
    if data.shape[1] <= SIGNAL_COL:
        raise ValueError(
            f"Expected at least {SIGNAL_COL + 1} columns, got {data.shape[1]}."
        )
    return data[:, SIGNAL_COL]


def load_signal_from_array(arr: np.ndarray) -> np.ndarray:
    """Accept a 1-D array (already extracted force channel) directly."""
    arr = np.asarray(arr, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("Signal array is empty.")
    return arr


# ── preprocessing ──────────────────────────────────────────────────────────────

def preprocess(x: np.ndarray, fs: float = FS,
               low: float = 0.3, high: float = 6.0, order: int = 4) -> np.ndarray:
    """Zero-mean → median filter → bandpass → min-max normalise."""
    x = x - np.mean(x)
    x = medfilt(x, kernel_size=9)
    nyq = 0.5 * fs
    lo, hi = max(low / nyq, 1e-6), min(high / nyq, 0.999999)
    if 0 < lo < hi < 1:
        b, a = butter(order, [lo, hi], btype="bandpass")
        try:
            x = filtfilt(b, a, x, method="gust")
        except ValueError:
            b, a = butter(max(1, order // 2), [lo, hi], btype="bandpass")
            x = filtfilt(b, a, x, method="gust")
    mn, mx = x.min(), x.max()
    return (x - mn) / (mx - mn) if mx > mn else np.zeros_like(x)


# ── feature extraction ─────────────────────────────────────────────────────────

def _zcr(x: np.ndarray) -> float:
    x = x - np.mean(x)
    return float(np.mean(np.abs(np.diff(np.signbit(x))).astype(float)))


def _mag_spectrum(x: np.ndarray, fs: float = FS):
    x = x - np.mean(x)
    N = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, d=1 / fs)
    mag = np.abs(X) / max(N, 1)
    if N > 1 and len(mag) > 2:
        mag[1:-1] *= 2
    return f, mag


def _bandpower(f: np.ndarray, psd: np.ndarray, fmin: float, fmax: float) -> float:
    mask = (f >= fmin) & (f < fmax)
    if not np.any(mask):
        return 0.0
    df = np.diff(f)
    d = df.mean() if len(df) else 0.0
    return float(np.sum(psd[mask]) * d)


def extract_features(x: np.ndarray, fs: float = FS) -> dict:
    """Extract 10 gait features from a preprocessed signal."""
    mean = float(np.mean(x))
    std  = float(np.std(x))
    rms  = float(np.sqrt(np.mean(x ** 2)))
    ptp  = float(np.ptp(x))
    zcr  = _zcr(x)

    f, mag = _mag_spectrum(x, fs)
    psd = mag ** 2

    if len(psd) > 1:
        k = 1 + int(np.argmax(psd[1:]))
        dom_freq = float(f[k])
        dom_mag  = float(mag[k])
        psd_n0   = psd[1:]
        f_n0     = f[1:]
        w = psd_n0 / (psd_n0.sum() + EPS)
        spec_centroid = float(np.sum(f_n0 * w))
    else:
        dom_freq = dom_mag = spec_centroid = 0.0

    bp_0p3_3 = _bandpower(f, psd, 0.3, 3.0)
    bp_3_6   = _bandpower(f, psd, 3.0, 6.0)

    return {
        "mean": mean, "std": std, "rms": rms, "ptp": ptp, "zcr": zcr,
        "dom_freq": dom_freq, "dom_mag": dom_mag, "spec_centroid": spec_centroid,
        "bp_0p3_3": bp_0p3_3, "bp_3_6": bp_3_6,
    }


def features_to_vector(feat: dict) -> np.ndarray:
    return np.array([feat[k] for k in FEATURE_NAMES], dtype=float)


# ── prediction + explanation ───────────────────────────────────────────────────

def predict(model, feat_vec: np.ndarray) -> tuple[str, float, dict]:
    """
    Run the trained pipeline on a feature vector.

    Returns
    -------
    label : "Control" | "Patient (Parkinson's)"
    confidence : 0–1 probability for the predicted class
    contributions : dict mapping feature name → signed contribution score
    """
    X = feat_vec.reshape(1, -1)
    label_int = model.predict(X)[0]
    prob = model.predict_proba(X)[0]
    confidence = float(prob[label_int])
    label = "Control" if label_int == 0 else "Patient (Parkinson's)"

    contributions = _explain(model, feat_vec)
    return label, confidence, contributions


def _explain(model, feat_vec: np.ndarray) -> dict:
    """
    Produce a signed contribution score per feature.

    For LogReg / SVM: coef × (scaled feature value).
    For RandomForest: feature_importance × sign(feat − training mean).
    Falls back to raw feature values if the architecture is unrecognised.
    """
    clf_step = model.named_steps.get("clf")
    scaler   = model.named_steps.get("scaler")

    scaled = scaler.transform(feat_vec.reshape(1, -1))[0] if scaler else feat_vec

    if hasattr(clf_step, "coef_"):
        coef = clf_step.coef_[0] if clf_step.coef_.ndim == 2 else clf_step.coef_
        scores = coef * scaled
    elif hasattr(clf_step, "feature_importances_"):
        direction = np.sign(scaled)
        scores = clf_step.feature_importances_ * direction
    else:
        scores = scaled

    return {name: float(scores[i]) for i, name in enumerate(FEATURE_NAMES)}


# ── dataset download ───────────────────────────────────────────────────────────

BASE_URL  = "https://physionet.org/static/published-projects/gaitpdb/1.0.0/"

CO_FILES = [
    "GaCo01_01.txt","GaCo02_01.txt","GaCo02_02.txt","GaCo03_01.txt","GaCo03_02.txt",
    "GaCo04_01.txt","GaCo04_02.txt","GaCo05_01.txt","GaCo05_02.txt","GaCo06_01.txt",
    "GaCo06_02.txt","GaCo07_01.txt","GaCo07_02.txt","GaCo08_01.txt","GaCo08_02.txt",
    "GaCo09_01.txt","GaCo09_02.txt","GaCo10_01.txt","GaCo10_02.txt","GaCo11_01.txt",
    "GaCo12_01.txt","GaCo13_01.txt","GaCo13_02.txt","GaCo14_01.txt","GaCo14_02.txt",
    "GaCo15_01.txt","GaCo15_02.txt","GaCo16_01.txt","GaCo16_02.txt","GaCo17_01.txt",
    "GaCo17_02.txt","GaCo22_01.txt",
]
PT_FILES = [
    "GaPt03_01.txt","GaPt04_01.txt","GaPt05_01.txt","GaPt06_01.txt","GaPt07_01.txt",
    "GaPt07_02.txt","GaPt08_01.txt","GaPt08_02.txt","GaPt09_01.txt","GaPt09_02.txt",
    "GaPt12_01.txt","GaPt12_02.txt","GaPt13_01.txt","GaPt13_02.txt",
    "GaPt14_01.txt","GaPt14_02.txt","GaPt15_01.txt","GaPt15_02.txt",
    "GaPt16_01.txt","GaPt16_02.txt","GaPt17_01.txt","GaPt17_02.txt",
    "GaPt18_01.txt","GaPt18_02.txt","GaPt19_01.txt","GaPt19_02.txt",
    "GaPt20_01.txt","GaPt20_02.txt","GaPt21_01.txt","GaPt21_02.txt",
    "GaPt22_01.txt","GaPt22_02.txt","GaPt23_01.txt","GaPt23_02.txt",
    "GaPt24_01.txt","GaPt24_02.txt","GaPt25_01.txt","GaPt25_02.txt",
    "GaPt26_01.txt","GaPt26_02.txt","GaPt27_01.txt","GaPt27_02.txt",
    "GaPt28_01.txt","GaPt28_02.txt","GaPt29_01.txt","GaPt29_02.txt",
    "GaPt30_01.txt","GaPt30_02.txt","GaPt31_01.txt","GaPt31_02.txt",
    "GaPt32_01.txt","GaPt33_01.txt","GaPt33_02.txt",
]
ALL_FILES = CO_FILES + PT_FILES


def _download_file(url: str, dst: str, retries: int = 4, timeout: int = 20) -> bool:
    if os.path.exists(dst):
        return True
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, \
                    open(dst, "wb") as f:
                while True:
                    buf = resp.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
            return True
        except Exception as e:
            if attempt == retries:
                print(f"[FAIL] {os.path.basename(dst)}: {e}")
                return False
            time.sleep(1.2 * attempt)
    return False


def download_dataset(data_dir: str = "gait_dataset_full") -> tuple[int, int]:
    """Download all PhysioNet files into data_dir. Returns (ok, fail) counts."""
    os.makedirs(data_dir, exist_ok=True)
    ssl._create_default_https_context = ssl._create_unverified_context
    socket.setdefaulttimeout(20)

    ok = fail = 0
    for fn in ALL_FILES:
        success = _download_file(
            BASE_URL + fn, os.path.join(data_dir, fn)
        )
        if success:
            ok += 1
        else:
            fail += 1
            print("  skipped:", fn)
    return ok, fail


def parse_label(filename: str) -> tuple[str, str]:
    """Return (label, subject_group) from a PhysioNet filename."""
    m = re.match(r"(GaCo|GaPt)(\d+)_", filename)
    label = "control" if "GaCo" in filename else "patient"
    subj  = m.group(2) if m else "NA"
    return label, f"{label}_{subj}"
