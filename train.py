"""
Train the gait classifier and save model.pkl + scaler stats for the web app.

Usage:
    python train.py [--data-dir gait_dataset_full] [--out model.pkl]
"""

import argparse
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupShuffleSplit,
    StratifiedGroupKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from model import (
    ALL_FILES,
    CO_FILES,
    download_dataset,
    extract_features,
    FEATURE_NAMES,
    load_signal_from_file,
    parse_label,
    preprocess,
    PT_FILES,
)

RANDOM_STATE = 42
TEST_SIZE    = 0.30
N_SPLITS_CV  = 5
N_JOBS       = -1


def build_dataframe(data_dir: str) -> pd.DataFrame:
    rows, skipped = [], []
    for fn in sorted(ALL_FILES):
        path = os.path.join(data_dir, fn)
        if not os.path.exists(path):
            continue
        try:
            label, group = parse_label(fn)
            sig = load_signal_from_file(path)
            x   = preprocess(sig)
            d   = extract_features(x)
            d["file"]  = fn
            d["label"] = label
            d["group"] = group
            rows.append(d)
        except Exception as e:
            skipped.append((fn, str(e)))

    if skipped:
        print("Skipped files (empty/malformed):")
        for fn, err in skipped:
            print(f"  {fn} | {err}")

    df = pd.DataFrame(rows)
    df = df[["file", "label", "group"] + FEATURE_NAMES]
    return df.replace([float("inf"), float("-inf")], float("nan")).dropna().reset_index(drop=True)


def split_subjects(df: pd.DataFrame):
    y      = df["label"].map({"control": 0, "patient": 1}).to_numpy()
    groups = df["group"].to_numpy()

    for seed in [RANDOM_STATE] + list(range(100, 200)):
        gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=seed)
        tr, te = next(gss.split(df, y, groups=groups))
        if df.iloc[tr]["label"].nunique() == 2 and df.iloc[te]["label"].nunique() == 2:
            return df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)

    raise RuntimeError("Could not find a valid train/test split with both classes represented.")


def balance(df: pd.DataFrame, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    n = min((df["label"] == "control").sum(), (df["label"] == "patient").sum())
    return pd.concat([
        df[df["label"] == "control"].sample(n, random_state=random_state),
        df[df["label"] == "patient"].sample(n, random_state=random_state),
    ]).sample(frac=1, random_state=random_state).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="gait_dataset_full")
    parser.add_argument("--out",      default="model.pkl")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        print("Downloading dataset...")
        ok, fail = download_dataset(args.data_dir)
        print(f"Downloads: {ok} ok, {fail} failed\n")

    print("Building feature dataframe...")
    df = build_dataframe(args.data_dir)
    print(f"Total samples: {len(df)}")
    print(df["label"].value_counts().to_string(), "\n")

    df_train, df_test = split_subjects(df)
    print("Train/test split (subject-wise):")
    print("  Train:", df_train["label"].value_counts().to_dict())
    print("  Test: ", df_test["label"].value_counts().to_dict())

    df_train = balance(df_train)
    print("Balanced train:", df_train["label"].value_counts().to_dict(), "\n")

    X_train = df_train[FEATURE_NAMES].to_numpy()
    y_train = df_train["label"].map({"control": 0, "patient": 1}).to_numpy()
    g_train = df_train["group"].to_numpy()

    X_test = df_test[FEATURE_NAMES].to_numpy()
    y_test = df_test["label"].map({"control": 0, "patient": 1}).to_numpy()

    cv = StratifiedGroupKFold(n_splits=min(N_SPLITS_CV, 5), shuffle=True, random_state=RANDOM_STATE)

    pipelines = {
        "LogReg": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "SVM-RBF": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced",
                        random_state=RANDOM_STATE)),
        ]),
        "RandomForest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                           random_state=RANDOM_STATE)),
        ]),
    }
    param_grids = {
        "LogReg":       {"clf__C": [0.5, 1, 5, 10]},
        "SVM-RBF":      {"clf__C": [1, 5, 10, 20], "clf__gamma": ["scale", 0.01]},
        "RandomForest": {"clf__max_depth": [None, 6, 10], "clf__min_samples_split": [2, 4, 6]},
    }

    print("Grid search on training set...")
    results, best_models = [], {}
    for name, pipe in pipelines.items():
        grid = GridSearchCV(pipe, param_grids[name], cv=cv, scoring="roc_auc",
                            n_jobs=N_JOBS, refit=True, verbose=0)
        grid.fit(X_train, y_train, groups=g_train)
        best_models[name] = grid.best_estimator_
        results.append((name, grid.best_score_, grid.best_params_))
        print(f"  {name}: CV AUC = {grid.best_score_:.3f} | {grid.best_params_}")

    best_name, best_auc, _ = max(results, key=lambda r: r[1])
    best = best_models[best_name]
    print(f"\nSelected: {best_name} (CV AUC = {best_auc:.3f})")

    best.fit(X_train, y_train)
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]

    print("\nHeld-out test set:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, target_names=["control", "patient"], digits=3))
    print("ROC AUC:", roc_auc_score(y_test, y_prob))

    payload = {
        "model":        best,
        "model_name":   best_name,
        "feature_names": FEATURE_NAMES,
        "train_auc":    best_auc,
        "test_auc":     roc_auc_score(y_test, y_prob),
    }
    with open(args.out, "wb") as f:
        pickle.dump(payload, f)
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
