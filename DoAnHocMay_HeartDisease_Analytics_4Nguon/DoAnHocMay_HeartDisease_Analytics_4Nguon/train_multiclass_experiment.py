"""Optional original-label 0..4 experiment on sources retaining multi-level labels.
Hungary's processed file contains only 0/1 labels, so it is excluded from this experiment.
Run: python train_multiclass_experiment.py
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from train_full_data import (
    COLUMNS, FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    DATA_FILES, build_preprocessor,
)

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "heart+disease"
OUT = ROOT / "outputs_multiclass_experiment"
OUT.mkdir(exist_ok=True)
SOURCES = {k: v for k, v in DATA_FILES.items() if k != "Hungary"}


def load_multiclass_sources():
    pieces = []
    for source, filename in SOURCES.items():
        part = pd.read_csv(DATA_DIR / filename, header=None, names=COLUMNS, na_values=["?"])
        part["source"] = source
        pieces.append(part)
    data = pd.concat(pieces, ignore_index=True)
    data["num"] = pd.to_numeric(data["num"], errors="coerce")
    data = data[data["num"].isin([0, 1, 2, 3, 4])].copy()
    for source in ["Switzerland", "Long Beach VA"]:
        data.loc[(data.source == source) & (data.chol == 0), "chol"] = np.nan
    data.loc[(data.source == "Long Beach VA") & (data.trestbps == 0), "trestbps"] = np.nan
    data["num"] = data["num"].astype(int)
    return data


def main():
    data = load_multiclass_sources()
    X = data[FEATURES]
    y = data["num"]
    source = data["source"]
    stratify_key = source.astype(str) + "__" + y.astype(str)
    group_key = source.astype(str) + "|" + data[FEATURES + ["num"]].apply(lambda row: "|".join(map(str, row.tolist())), axis=1)

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=142)
    train_idx, test_idx = next(outer.split(X, stratify_key, groups=group_key))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    strata_train, groups_train = stratify_key.iloc[train_idx], group_key.iloc[train_idx]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=143)
    splits = list(cv.split(X_train, y_train, groups=groups_train))

    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=500, random_state=42,
            class_weight="balanced_subsample", min_samples_leaf=2,
        )),
    ])
    cv_result = cross_validate(
        model, X_train, y_train, cv=splits,
        scoring={"accuracy": "accuracy", "f1_macro": "f1_macro"},
        n_jobs=-1, return_train_score=False,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    labels = [0, 1, 2, 3, 4]
    report = classification_report(
        y_test, pred, labels=labels, output_dict=True, zero_division=0,
    )
    metrics = {
        "scope": "Cleveland + Switzerland + Long Beach VA; Hungary excluded because processed labels are binary only",
        "n_samples": int(len(data)),
        "n_features": len(FEATURES),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "original_label_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "cv_accuracy_mean": float(cv_result["test_accuracy"].mean()),
        "cv_accuracy_std": float(cv_result["test_accuracy"].std()),
        "cv_f1_macro_mean": float(cv_result["test_f1_macro"].mean()),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "classification_report": report,
        "source_counts": {str(k): int(v) for k, v in source.value_counts().items()},
        "warning": "Exploratory classification of original dataset labels, not clinical severity stages or diagnosis.",
    }
    joblib.dump(model, ROOT / "heart_model_multiclass_experiment.pkl", compress=3)
    with open(OUT / "multiclass_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pred_frame = data.iloc[test_idx][FEATURES + ["source", "num"]].copy()
    pred_frame["num_predicted"] = pred
    pred_frame.to_csv(OUT / "multiclass_test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.crosstab(data["source"], data["num"]).to_csv(
        OUT / "original_num_by_source.csv", encoding="utf-8-sig"
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, ensure_ascii=False, indent=2))
    print("Classification report:\n", classification_report(y_test, pred, labels=labels, zero_division=0))
    print(f"Saved: {ROOT / 'heart_model_multiclass_experiment.pkl'}")


if __name__ == "__main__":
    main()
