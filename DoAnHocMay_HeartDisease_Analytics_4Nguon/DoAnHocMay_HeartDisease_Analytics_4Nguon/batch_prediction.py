"""Xử lý dự đoán hàng loạt: đọc tệp, kiểm tra dữ liệu, dự đoán, đối chiếu.

Module này không phụ thuộc Streamlit để có thể kiểm thử độc lập.
"""
from __future__ import annotations

import csv
import io
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from train_full_data import FEATURES, NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# Quy tắc miền giá trị cho 13 thuộc tính
# ---------------------------------------------------------------------------
ALLOWED_CODES: dict[str, list[float]] = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}
VALID_RANGES: dict[str, tuple[float, float]] = {
    "age": (1, 120),
    "trestbps": (50, 250),
    "chol": (50, 700),
    "thalach": (50, 250),
    "oldpeak": (-5, 10),
}
# Giống quy tắc khi huấn luyện: số 0 ở hai cột này là "chưa đo".
ZERO_AS_MISSING = ["trestbps", "chol"]

RULE_TEXT = {
    "age": "Số năm, 1–120",
    "sex": "1 = nam, 0 = nữ (nhận cả chữ Nam/Nữ)",
    "cp": "1, 2, 3, 4",
    "trestbps": "mmHg, 50–250 (0 = chưa đo)",
    "chol": "mg/dl, 50–700 (0 = chưa đo)",
    "fbs": "0 hoặc 1 (nhận cả Có/Không)",
    "restecg": "0, 1, 2",
    "thalach": "nhịp/phút, 50–250",
    "exang": "0 hoặc 1 (nhận cả Có/Không)",
    "oldpeak": "-5 đến 10, cho phép dấu phẩy thập phân",
    "slope": "1, 2, 3",
    "ca": "0, 1, 2, 3",
    "thal": "3, 6, 7",
}

ID_CANDIDATES = ["ma_bn", "mabn", "id", "patient_id", "ma", "stt", "ho_ten", "ten"]
LABEL_CANDIDATES = ["target", "nhan_thuc_te", "nhan", "label", "num"]

WORD_MAP = {
    "sex": {"nam": 1, "male": 1, "m": 1, "nu": 0, "female": 0, "f": 0},
    "fbs": {"co": 1, "yes": 1, "khong": 0, "no": 0},
    "exang": {"co": 1, "yes": 1, "khong": 0, "no": 0},
}

SCORE_BINS = [0, 0.3, 0.7, 1.0001]
SCORE_LABELS = ["Điểm thấp (< 0,3)", "Trung gian (0,3–0,7)", "Điểm cao (≥ 0,7)"]


def strip_accents(text: str) -> str:
    text = unicodedata.normalize("NFD", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def normalize_header(name: Any) -> str:
    return strip_accents(str(name)).strip().lower().replace(" ", "_").replace("-", "_")


# ---------------------------------------------------------------------------
# Đọc tệp
# ---------------------------------------------------------------------------
def read_table(raw: bytes, file_name: str) -> tuple[pd.DataFrame, dict[str, str]]:
    """Đọc CSV/Excel. Tự nhận dấu phân cách ',' ';' tab và mã hóa UTF-8/Windows."""
    name = file_name.lower()
    info: dict[str, str] = {}
    if name.endswith(".xlsx"):
        frame = pd.read_excel(io.BytesIO(raw), dtype=object)
        info["Định dạng"] = "Excel (.xlsx)"
    else:
        text = None
        for enc in ("utf-8-sig", "cp1258", "latin-1"):
            try:
                text = raw.decode(enc)
                info["Mã hóa"] = enc
                break
            except UnicodeDecodeError:
                continue
        first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
        counts = {sep: first_line.count(sep) for sep in [",", ";", "\t"]}
        sep = max(counts, key=counts.get) if max(counts.values()) > 0 else ","
        info["Định dạng"] = "CSV"
        info["Dấu phân cách"] = {",": "dấu phẩy", ";": "dấu chấm phẩy", "\t": "tab"}[sep]
        frame = pd.read_csv(io.StringIO(text), sep=sep, dtype=object, keep_default_na=False,
                            quoting=csv.QUOTE_MINIMAL, skipinitialspace=True)
    frame.columns = [normalize_header(c) for c in frame.columns]
    frame = frame.replace({"": np.nan})
    frame = frame.loc[:, [not str(c).startswith("unnamed") for c in frame.columns]]
    return frame.reset_index(drop=True), info


def find_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in frame.columns:
            return c
    return None


# ---------------------------------------------------------------------------
# Kiểm tra dữ liệu
# ---------------------------------------------------------------------------
def _to_number(value: Any, col: str) -> tuple[float, str | None]:
    """Trả về (số, ghi chú chuyển đổi). NaN nếu không đổi được."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan, None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value), None
    text = str(value).strip()
    if text in {"", "?", "na", "NA", "NaN", "nan", "null", "None", "-"}:
        return np.nan, None
    key = strip_accents(text).lower()
    if col in WORD_MAP and key in WORD_MAP[col]:
        return float(WORD_MAP[col][key]), f"Đổi chữ '{text}' thành {WORD_MAP[col][key]}"
    try:
        return float(text.replace(",", ".")), None
    except ValueError:
        return np.nan, "not_number"


def validate_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Trả về (X đã làm sạch, bảng vấn đề, bảng trạng thái từng dòng)."""
    missing_cols = [c for c in FEATURES if c not in frame.columns]
    if missing_cols:
        raise ValueError("Thiếu cột bắt buộc: " + ", ".join(missing_cols))

    id_col = find_column(frame, ID_CANDIDATES)
    ids = frame[id_col].astype(str) if id_col else pd.Series([f"Dòng {i + 1}" for i in range(len(frame))])
    x = pd.DataFrame(index=frame.index, columns=FEATURES, dtype=float)
    issues: list[dict[str, Any]] = []

    def add(i, col, value, problem, action, level):
        issues.append({"Dòng": i + 1, "Mã": ids.iloc[i], "Cột": col, "Giá trị nhập": value,
                       "Vấn đề": problem, "Cách xử lý": action, "Mức": level})

    for col in FEATURES:
        for i, raw in frame[col].items():
            num, note = _to_number(raw, col)
            if note == "not_number":
                add(i, col, raw, "Không phải số", "Chuyển thành thiếu", "Lỗi")
                num = np.nan
            elif note:
                add(i, col, raw, note, "Đã chuyển đổi", "Thông tin")
            if np.isfinite(num):
                if col in ZERO_AS_MISSING and num == 0:
                    add(i, col, raw, "Giá trị 0 (theo quy tắc huấn luyện là chưa đo)", "Chuyển thành thiếu", "Cảnh báo")
                    num = np.nan
                elif col in ALLOWED_CODES and num not in ALLOWED_CODES[col]:
                    allowed = ", ".join(str(int(v)) for v in ALLOWED_CODES[col])
                    add(i, col, raw, f"Mã không hợp lệ (chỉ nhận {allowed})", "Chuyển thành thiếu", "Lỗi")
                    num = np.nan
                elif col in VALID_RANGES and not (VALID_RANGES[col][0] <= num <= VALID_RANGES[col][1]):
                    lo, hi = VALID_RANGES[col]
                    add(i, col, raw, f"Ngoài khoảng hợp lý {lo:g}–{hi:g}", "Chuyển thành thiếu", "Lỗi")
                    num = np.nan
            x.at[i, col] = num

    observed = x.notna().sum(axis=1)
    completeness = observed / len(FEATURES) * 100
    status = pd.DataFrame({
        "Dòng": np.arange(1, len(x) + 1),
        "Mã": ids.values,
        "Số thuộc tính có dữ liệu": observed.values,
        "Độ đầy đủ (%)": completeness.round(1).values,
    }, index=x.index)
    status["Được dự đoán"] = observed > 0
    status["Độ tin cậy dữ liệu"] = np.select(
        [observed == 0, completeness >= 100, completeness >= 70],
        ["Bỏ qua – dòng trống", "Đầy đủ", "Khá"], default="Thấp – thiếu nhiều")
    for i in status.index[observed == 0]:
        add(i, "(cả dòng)", "", "Không có thuộc tính nào", "Không dự đoán", "Lỗi")

    dup_mask = x.duplicated(keep=False) & (observed > 0)
    for i in status.index[dup_mask]:
        add(i, "(cả dòng)", "", "Trùng hoàn toàn với một dòng khác", "Vẫn dự đoán", "Cảnh báo")

    issues_df = pd.DataFrame(issues, columns=["Dòng", "Mã", "Cột", "Giá trị nhập", "Vấn đề", "Cách xử lý", "Mức"])
    if not issues_df.empty:
        issues_df["Giá trị nhập"] = issues_df["Giá trị nhập"].astype(str)
        issues_df = issues_df.sort_values(["Dòng", "Cột"]).reset_index(drop=True)
    return x, issues_df, status


def parse_labels(frame: pd.DataFrame) -> tuple[pd.Series | None, str | None]:
    col = find_column(frame, LABEL_CANDIDATES)
    if col is None:
        return None, None
    y = pd.to_numeric(frame[col].astype(str).str.replace(",", "."), errors="coerce")
    if col == "num":
        y = (y > 0).astype(float).where(y.notna())
    y = y.where(y.isin([0, 1]))
    if y.notna().sum() == 0:
        return None, None
    return y, col


# ---------------------------------------------------------------------------
# Dự đoán
# ---------------------------------------------------------------------------
def score_class1(model: Any, x: pd.DataFrame) -> np.ndarray:
    proba = model.predict_proba(x)
    classes = list(model.classes_)
    return proba[:, classes.index(1)]


def predict_batch(models: dict[str, Any], main_model: str, x: pd.DataFrame,
                  status: pd.DataFrame, compare_all: bool = True) -> pd.DataFrame:
    rows = status["Được dự đoán"].values
    xv = x.loc[rows]
    out = pd.DataFrame(index=x.index)
    out["Nhãn dự đoán"] = "Không dự đoán"
    out["Dự đoán"] = np.nan
    out["Điểm lớp 1"] = np.nan
    out["Nhóm điểm"] = "—"
    if xv.empty:
        return out
    model = models[main_model]
    pred = model.predict(xv).astype(int)
    score = score_class1(model, xv)
    out.loc[rows, "Dự đoán"] = pred
    out.loc[rows, "Nhãn dự đoán"] = ["Có ghi nhận bệnh (1)" if p == 1 else "Không ghi nhận bệnh (0)" for p in pred]
    out.loc[rows, "Điểm lớp 1"] = score
    out.loc[rows, "Nhóm điểm"] = pd.cut(score, SCORE_BINS, labels=SCORE_LABELS, right=False).astype(str)
    if compare_all and len(models) > 1:
        votes = np.zeros(len(xv))
        for name, m in models.items():
            s = score_class1(m, xv)
            out.loc[rows, f"Điểm {name}"] = s
            votes += (m.predict(xv).astype(int) == 1)
        n = len(models)
        out.loc[rows, "Số mô hình chọn lớp 1"] = votes.astype(int)
        agree = np.maximum(votes, n - votes)
        out.loc[rows, "Đồng thuận"] = np.where(agree == n, f"{n}/{n} đồng ý",
                                               np.where(agree >= n - 1, f"{int(n-1)}/{n} đồng ý", "Không thống nhất"))
    review = (out["Điểm lớp 1"].between(0.4, 0.6))
    if "Đồng thuận" in out:
        review |= out["Đồng thuận"].eq("Không thống nhất")
    out["Cần xem xét"] = np.where(out["Dự đoán"].notna() & review, "Có", "")
    return out


# ---------------------------------------------------------------------------
# Đối chiếu nhãn và so sánh với dữ liệu huấn luyện
# ---------------------------------------------------------------------------
def evaluate(y_true: pd.Series, y_pred: pd.Series, y_score: pd.Series) -> dict[str, Any]:
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    mask = y_true.notna() & y_pred.notna()
    yt, yp, ys = y_true[mask].astype(int), y_pred[mask].astype(int), y_score[mask].astype(float)
    res = {
        "n": int(mask.sum()),
        "Accuracy": accuracy_score(yt, yp),
        "Precision lớp 1": precision_score(yt, yp, zero_division=0),
        "Recall lớp 1": recall_score(yt, yp, zero_division=0),
        "F1 lớp 1": f1_score(yt, yp, zero_division=0),
        "ROC-AUC": roc_auc_score(yt, ys) if yt.nunique() == 2 else np.nan,
        "cm": confusion_matrix(yt, yp, labels=[0, 1]).tolist(),
    }
    return res


def compare_with_training(x: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        up, tr = x[col], train[col]
        row = {
            "Thuộc tính": col,
            "Thiếu trong file (%)": up.isna().mean() * 100,
            "Thiếu khi huấn luyện (%)": tr.isna().mean() * 100,
        }
        if col in NUMERIC_FEATURES:
            lo, hi = tr.min(), tr.max()
            row.update({
                "TB file": up.mean(), "TB huấn luyện": tr.mean(),
                "Khoảng đã học": f"{lo:g} – {hi:g}",
                "Số giá trị ngoài khoảng đã học": int(((up < lo) | (up > hi)).sum()),
            })
        else:
            seen = set(tr.dropna().unique())
            row.update({
                "TB file": np.nan, "TB huấn luyện": np.nan,
                "Khoảng đã học": ", ".join(str(int(v)) for v in sorted(seen)),
                "Số giá trị ngoài khoảng đã học": int((~up.dropna().isin(seen)).sum()),
            })
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tệp mẫu
# ---------------------------------------------------------------------------
def template_frame() -> pd.DataFrame:
    rows = [
        {"ma_bn": "BN001", "age": 58, "sex": 1, "cp": 4, "trestbps": 150, "chol": 270, "fbs": 0, "restecg": 2,
         "thalach": 111, "exang": 1, "oldpeak": 2.8, "slope": 2, "ca": 2, "thal": 7, "ghi_chu": "Ví dụ đủ dữ liệu"},
        {"ma_bn": "BN002", "age": 42, "sex": 0, "cp": 3, "trestbps": 120, "chol": 210, "fbs": 0, "restecg": 0,
         "thalach": 165, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3, "ghi_chu": "Ví dụ đủ dữ liệu"},
        {"ma_bn": "BN003", "age": 61, "sex": 1, "cp": 4, "trestbps": 135, "chol": None, "fbs": 0, "restecg": 1,
         "thalach": 120, "exang": 1, "oldpeak": 1.5, "slope": None, "ca": None, "thal": None,
         "ghi_chu": "Ví dụ để trống ô chưa đo"},
    ]
    return pd.DataFrame(rows, columns=["ma_bn"] + FEATURES + ["ghi_chu"])


def rules_frame() -> pd.DataFrame:
    return pd.DataFrame({"Cột": FEATURES, "Giá trị hợp lệ": [RULE_TEXT[c] for c in FEATURES]})
