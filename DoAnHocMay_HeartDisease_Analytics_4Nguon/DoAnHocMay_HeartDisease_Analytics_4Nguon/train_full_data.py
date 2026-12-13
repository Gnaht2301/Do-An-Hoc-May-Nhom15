"""Train a binary heart-disease model using all four processed UCI source files.
Run from the DoAnHocMay project directory: python train_full_data.py
"""
from pathlib import Path
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
)
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold, cross_validate, LeaveOneGroupOut,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "heart+disease"
OUTPUT_DIR = ROOT / "outputs_full_data"
OUTPUT_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
DATA_FILES = {
    "Cleveland": "processed.cleveland.data",
    "Hungary": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "Long Beach VA": "processed.va.data",
}
FEATURES = COLUMNS[:-1]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]


def load_all_sources(apply_zero_sentinel_rules: bool = True) -> pd.DataFrame:
    frames = []
    for source, filename in DATA_FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
        part = pd.read_csv(path, header=None, names=COLUMNS, na_values=["?"])
        if part.shape[1] != len(COLUMNS):
            raise ValueError(f"{filename} không có đúng 14 cột.")
        part["source"] = source
        frames.append(part)

    data = pd.concat(frames, ignore_index=True)
    data["num"] = pd.to_numeric(data["num"], errors="coerce")
    if data["num"].isna().any():
        raise ValueError("Có nhãn num bị thiếu hoặc không chuyển được sang số.")

    # Binary target: 0 remains class 0; every positive disease grade becomes class 1.
    data["target"] = (data["num"] > 0).astype(int)

    # Data-quality rules based on the inspected source files:
    # cholesterol=0 occurs for every Switzerland row and many VA rows, so it is
    # treated as 'not measured' rather than a valid serum cholesterol value.
    # resting blood pressure=0 occurs once in Long Beach VA and is treated likewise.
    if apply_zero_sentinel_rules:
        for source in ["Switzerland", "Long Beach VA"]:
            data.loc[(data["source"] == source) & (data["chol"] == 0), "chol"] = np.nan
        data.loc[(data["source"] == "Long Beach VA") & (data["trestbps"] == 0), "trestbps"] = np.nan

    return data


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def make_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(
            random_state=42, class_weight="balanced", min_samples_leaf=3
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, random_state=42,
            class_weight="balanced_subsample", min_samples_leaf=2
        ),
    }


def main():
    data = load_all_sources()
    print("=== QUY MÔ DỮ LIỆU ===")
    print(data.groupby("source").size().to_string())
    print(f"Tổng số mẫu: {len(data)}")
    print("\n=== PHÂN BỐ TARGET THEO NGUỒN ===")
    print(pd.crosstab(data["source"], data["target"], margins=True).to_string())
    print("\n=== GIÁ TRỊ THIẾU SAU KIỂM TRA ZERO-SENTINEL ===")
    print(data[FEATURES].isna().sum().to_string())

    audit_records = []
    for source_name, part in data.groupby("source"):
        missing_cells = int(part[FEATURES].isna().sum().sum())
        audit_records.append({
            "Nguồn": source_name,
            "Số mẫu": len(part),
            "Target 0": int((part["target"] == 0).sum()),
            "Target 1": int((part["target"] == 1).sum()),
            "Ô thiếu trong 13 thuộc tính": missing_cells,
            "Tỷ lệ ô thiếu (%)": 100 * missing_cells / (len(part) * len(FEATURES)),
            "Số dòng có ít nhất một giá trị thiếu": int(part[FEATURES].isna().any(axis=1).sum()),
        })
    source_audit = pd.DataFrame(audit_records)
    source_audit.to_csv(OUTPUT_DIR / "source_data_audit.csv", index=False, encoding="utf-8-sig")

    feature_audit = pd.DataFrame({
        "Thuộc tính": FEATURES,
        "Số ô thiếu": [int(data[c].isna().sum()) for c in FEATURES],
        "Tỷ lệ thiếu (%)": [float(data[c].isna().mean() * 100) for c in FEATURES],
    })
    feature_audit.to_csv(OUTPUT_DIR / "feature_missing_audit.csv", index=False, encoding="utf-8-sig")

    duplicate_mask = data.duplicated(subset=FEATURES + ["num", "source"], keep=False)
    duplicate_rows = data.loc[duplicate_mask, ["source"] + FEATURES + ["num", "target"]]
    duplicate_rows.to_csv(OUTPUT_DIR / "exact_duplicate_rows_to_review.csv", index=False, encoding="utf-8-sig")
    print(f"\nSố dòng nằm trong nhóm trùng khớp hoàn toàn (cùng nguồn, cùng 13 thuộc tính và num): {int(duplicate_mask.sum())}")
    print("Các dòng trùng được giữ lại vì tệp không có mã bệnh nhân để xác minh đó có phải cùng một người hay không; chúng được gom cùng fold khi chia dữ liệu.")

    # Keep source metadata for auditing/splitting only; never feed it as a feature.
    X = data[FEATURES].copy()
    y = data["target"].copy()
    source = data["source"].copy()

    # Group exact duplicate rows from the same source so identical records cannot
    # be split between Train and Test. Stratify by source + binary target.
    stratify_key = source.astype(str) + "__" + y.astype(str)
    record_group = source.astype(str) + "|" + data[FEATURES + ["num"]].apply(lambda row: "|".join(map(str, row.tolist())), axis=1)
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(X, stratify_key, groups=record_group))
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
    source_train, source_test = source.iloc[train_idx], source.iloc[test_idx]
    groups_train = record_group.iloc[train_idx]
    strata_train = stratify_key.iloc[train_idx]
    print(f"\nTrain: {len(X_train)} mẫu | Test: {len(X_test)} mẫu")
    print("Phân bố nguồn trong Test:")
    print(pd.crosstab(source_test, y_test).to_string())

    preprocessor = build_preprocessor()
    models = make_models()
    cv_builder = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
    cv_splits = list(cv_builder.split(X_train, strata_train, groups=groups_train))
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}
    records = []
    fitted_pipelines = {}

    for name, classifier in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ])
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv_splits, scoring=scoring, n_jobs=-1,
            return_train_score=False,
        )
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe
        records.append({
            "Mô hình": name,
            "CV Accuracy trung bình": scores["test_accuracy"].mean(),
            "CV Accuracy độ lệch chuẩn": scores["test_accuracy"].std(),
            "CV F1 trung bình": scores["test_f1"].mean(),
            "CV ROC-AUC trung bình": scores["test_roc_auc"].mean(),
        })

    results = pd.DataFrame(records).sort_values(
        "CV Accuracy trung bình", ascending=False
    ).reset_index(drop=True)
    print("\n=== SO SÁNH 5 MÔ HÌNH (5-FOLD CV TRÊN TRAIN) ===")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False, encoding="utf-8-sig")

    best_name = results.loc[0, "Mô hình"]
    best_model = fitted_pipelines[best_name]
    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    metrics = {
        "selected_model_by_cv_accuracy": best_name,
        "test_samples": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_class_1": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_class_1": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_class_1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": __import__("sklearn.metrics").metrics.confusion_matrix(y_test, predictions).tolist(),
        "features": FEATURES,
        "source_counts": data["source"].value_counts().to_dict(),
    }
    print("\n=== KẾT QUẢ TRÊN TEST ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, predictions, target_names=["Không bệnh", "Có bệnh"], zero_division=0))

    with open(OUTPUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Save held-out predictions so the application can show per-source test results.
    test_predictions = X_test.copy()
    test_predictions["source"] = source_test.values
    test_predictions["target_actual"] = y_test.values
    test_predictions["target_predicted"] = predictions
    test_predictions["score_target_1"] = probabilities
    test_predictions.to_csv(
        OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )

    # Save every fitted algorithm so the app can run side-by-side predictions.
    joblib.dump(fitted_pipelines, ROOT / "models_all.pkl", compress=3)

    # Global, model-agnostic importance: how much each raw input feature affects
    # held-out ROC-AUC when its values are permuted.
    perm = permutation_importance(
        best_model, X_test, y_test, scoring="roc_auc",
        n_repeats=8, random_state=42, n_jobs=-1,
    )
    importance = pd.DataFrame({
        "Thuộc tính": FEATURES,
        "Mức giảm ROC-AUC trung bình": perm.importances_mean,
        "Độ lệch chuẩn": perm.importances_std,
    }).sort_values("Mức giảm ROC-AUC trung bình", ascending=False)
    importance.to_csv(
        OUTPUT_DIR / "permutation_importance.csv", index=False, encoding="utf-8-sig"
    )

    # Preserve original label availability by source. Hungary's processed file
    # only carries binary labels, so a global 0..4 experiment cannot use it as-is.
    multiclass_rows = []
    for source_name, part in data.groupby("source"):
        for label, count in part["num"].value_counts(dropna=False).sort_index().items():
            multiclass_rows.append({
                "Nguồn": source_name,
                "Nhãn num gốc": int(label),
                "Số mẫu": int(count),
            })
    pd.DataFrame(multiclass_rows).to_csv(
        OUTPUT_DIR / "original_label_availability.csv", index=False, encoding="utf-8-sig"
    )

    data.to_csv(
        OUTPUT_DIR / "combined_cleaned_dataset.csv", index=False, encoding="utf-8-sig"
    )

    plt.figure(figsize=(7, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, display_labels=["Không bệnh", "Có bệnh"], cmap="Blues"
    )
    plt.title(f"Confusion Matrix – {best_name} (4 nguồn)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    plt.figure(figsize=(7, 5))
    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title(f"ROC Curve – {best_name} (4 nguồn)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve.png", dpi=160)
    plt.close()

    # Additional source-held-out check: train on 3 institutions, test on the unseen one.
    print("\n=== KIỂM TRA BỎ TỪNG NGUỒN (LEAVE-ONE-SOURCE-OUT) ===")
    logo_records = []
    logo = LeaveOneGroupOut()
    for train_idx, test_idx in logo.split(X, y, groups=source):
        fold_model = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", models[best_name]),
        ])
        fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_pred = fold_model.predict(X.iloc[test_idx])
        fold_prob = fold_model.predict_proba(X.iloc[test_idx])[:, 1]
        source_name = source.iloc[test_idx].iloc[0]
        record = {
            "Nguồn kiểm tra chưa từng thấy": source_name,
            "Số mẫu": int(len(test_idx)),
            "Accuracy": float(accuracy_score(y.iloc[test_idx], fold_pred)),
            "F1 lớp 1": float(f1_score(y.iloc[test_idx], fold_pred, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y.iloc[test_idx], fold_prob))
                if y.iloc[test_idx].nunique() == 2 else None,
        }
        logo_records.append(record)
    logo_df = pd.DataFrame(logo_records)
    print(logo_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    logo_df.to_csv(OUTPUT_DIR / "leave_one_source_out.csv", index=False, encoding="utf-8-sig")

    model_path = ROOT / "heart_model.pkl"
    joblib.dump(best_model, model_path)
    metadata = {
        "dataset": "Heart Disease – 4 processed sources",
        "sources": DATA_FILES,
        "n_samples": int(len(data)),
        "n_features": len(FEATURES),
        "features": FEATURES,
        "target_rule": "target = 0 if num == 0 else 1 if num > 0",
        "selected_model": best_name,
        "split": "80/20 StratifiedGroupKFold, stratified by source + target; exact duplicate rows grouped",
        "preprocessing": {
            "numeric": "median imputation + StandardScaler + missing indicators",
            "categorical": "most-frequent imputation + OneHotEncoder + missing indicators",
            "zero_sentinels": "chol=0 in Switzerland/Long Beach VA and trestbps=0 in Long Beach VA treated as missing",
        },
        "excluded_from_model": ["source", "num"],
        "saved_models": list(fitted_pipelines.keys()),
        "caution": "Educational demonstration only; not a medical diagnosis tool.",
    }
    with open(ROOT / "heart_model_meta.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu mô hình: {model_path}")
    print(f"Đã lưu báo cáo kết quả: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
