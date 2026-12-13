"""Heart Disease Analytics – Streamlit application using four processed sources.
Run: streamlit run app.py
Training: python train_full_data.py
Optional original-label experiment: python train_multiclass_experiment.py
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import batch_prediction as bp
from train_full_data import (
    COLUMNS,
    FEATURES,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    DATA_FILES,
    load_all_sources,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "heart+disease"
OUT_DIR = ROOT / "outputs_full_data"
MODEL_PATH = ROOT / "heart_model.pkl"
MODELS_PATH = ROOT / "models_all.pkl"
META_PATH = ROOT / "heart_model_meta.json"
MULTI_MODEL_PATH = ROOT / "heart_model_multiclass_experiment.pkl"
MULTI_METRICS_PATH = ROOT / "outputs_multiclass_experiment" / "multiclass_metrics.json"

SOURCE_ORDER = ["Cleveland", "Hungary", "Switzerland", "Long Beach VA"]
FEATURE_LABELS = {
    "age": "Tuổi",
    "sex": "Giới tính",
    "cp": "Loại đau ngực",
    "trestbps": "Huyết áp lúc nghỉ",
    "chol": "Cholesterol",
    "fbs": "Đường huyết lúc đói",
    "restecg": "Điện tâm đồ lúc nghỉ",
    "thalach": "Nhịp tim tối đa",
    "exang": "Đau thắt ngực khi gắng sức",
    "oldpeak": "Oldpeak – chênh xuống ST",
    "slope": "Độ dốc đoạn ST",
    "ca": "Số mạch máu chính (ca)",
    "thal": "Mã kết quả Thal",
}
FEATURE_INFO = {
    "age": "Tuổi, tính theo năm.",
    "sex": "Mã giới tính: 1 = nam, 0 = nữ trong bộ dữ liệu.",
    "cp": "Loại đau ngực, mã 1–4 theo mô tả của bộ dữ liệu.",
    "trestbps": "Huyết áp lúc nghỉ, mmHg.",
    "chol": "Cholesterol huyết thanh, mg/dl.",
    "fbs": "Đường huyết lúc đói > 120 mg/dl: 1 = có, 0 = không.",
    "restecg": "Mã kết quả điện tâm đồ lúc nghỉ.",
    "thalach": "Nhịp tim tối đa đạt được trong kiểm tra.",
    "exang": "Đau thắt ngực do gắng sức: 1 = có, 0 = không.",
    "oldpeak": "Mức chênh xuống đoạn ST khi gắng sức so với lúc nghỉ.",
    "slope": "Mã độ dốc đoạn ST tại đỉnh gắng sức.",
    "ca": "Số mạch máu chính được ghi nhận bằng fluoroscopy (mã 0–3).",
    "thal": "Mã kết quả kiểm tra Thal trong bộ dữ liệu.",
}

st.set_page_config(
    page_title="Heart Disease Analytics",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Đang đọc và kiểm tra bốn nguồn dữ liệu...")
def get_data(cleaned: bool = True) -> pd.DataFrame:
    return load_all_sources(apply_zero_sentinel_rules=cleaned)


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_models() -> dict[str, Any]:
    if MODELS_PATH.exists():
        models = joblib.load(MODELS_PATH)
        if isinstance(models, dict) and models:
            return models
    if MODEL_PATH.exists():
        return {"Random Forest": joblib.load(MODEL_PATH)}
    return {}


@st.cache_data(show_spinner=False)
def read_csv_if_exists(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, encoding="utf-8-sig")


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def target_text(value: Any) -> str:
    try:
        return "Có ghi nhận bệnh (1)" if int(value) == 1 else "Không ghi nhận bệnh (0)"
    except Exception:
        return str(value)


def source_audit(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for source, part in data.groupby("source", sort=False):
        missing = int(part[FEATURES].isna().sum().sum())
        rows.append({
            "Nguồn": source,
            "Số mẫu": len(part),
            "Target 0": int((part.target == 0).sum()),
            "Target 1": int((part.target == 1).sum()),
            "Ô thiếu": missing,
            "Tỷ lệ ô thiếu (%)": missing / (len(part) * len(FEATURES)) * 100,
            "Dòng có ít nhất một ô thiếu": int(part[FEATURES].isna().any(axis=1).sum()),
        })
    result = pd.DataFrame(rows)
    result["Nguồn"] = pd.Categorical(result["Nguồn"], SOURCE_ORDER, ordered=True)
    return result.sort_values("Nguồn").reset_index(drop=True)


def feature_audit(data: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame({
        "Thuộc tính": FEATURES,
        "Ý nghĩa": [FEATURE_INFO[x] for x in FEATURES],
        "Số ô thiếu": [int(data[x].isna().sum()) for x in FEATURES],
        "Tỷ lệ thiếu (%)": [float(data[x].isna().mean() * 100) for x in FEATURES],
        "Số giá trị hợp lệ": [int(data[x].notna().sum()) for x in FEATURES],
    })
    return result.sort_values("Tỷ lệ thiếu (%)", ascending=False).reset_index(drop=True)


def test_predictions() -> pd.DataFrame:
    return read_csv_if_exists(str(OUT_DIR / "test_predictions.csv"))


def metric_pct(value: Any) -> str:
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "—"


def excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            if frame is None:
                continue
            safe_name = name[:31]
            frame.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = ws.dimensions
            for col_cells in ws.columns:
                letter = col_cells[0].column_letter
                max_len = max((len(str(c.value)) if c.value is not None else 0) for c in col_cells[:150])
                ws.column_dimensions[letter].width = min(max(max_len + 2, 12), 42)
    return buffer.getvalue()


def parse_upload(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    try:
        return pd.read_csv(uploaded_file, na_values=["?", "", "NA", "NaN", "null"])
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding="latin-1", na_values=["?", "", "NA", "NaN", "null"])


def normalize_input_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    missing_cols = [c for c in FEATURES if c not in frame.columns]
    if missing_cols:
        raise ValueError("Thiếu cột bắt buộc: " + ", ".join(missing_cols))
    x = frame[FEATURES].copy()
    issues = []
    for col in FEATURES:
        before = x[col].copy()
        x[col] = pd.to_numeric(x[col].replace({"?": np.nan, "": np.nan, "NA": np.nan}), errors="coerce")
        invalid = before.notna() & before.astype(str).str.strip().ne("") & x[col].isna()
        if invalid.any():
            issues.append(f"{col}: {int(invalid.sum())} giá trị không phải số đã được chuyển thành thiếu.")
    return x, issues


def predict_frame(model: Any, x: pd.DataFrame) -> pd.DataFrame:
    pred = model.predict(x).astype(int)
    result = pd.DataFrame({
        "Dự đoán": pred,
        "Nhãn dự đoán": [target_text(v) for v in pred],
    }, index=x.index)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        classes = list(model.classes_)
        if 1 in classes:
            p1 = proba[:, classes.index(1)]
        else:
            p1 = np.full(len(x), np.nan)
        result["Điểm mô hình cho lớp 1"] = p1
        result["Điểm mô hình cho lớp 0"] = 1 - p1
    return result


def sidebar_navigation() -> str:
    st.sidebar.title("❤️ Heart Disease")
    st.sidebar.caption("Phân tích dữ liệu đa nguồn và học máy")
    page = st.sidebar.radio(
        "Điều hướng",
        [
            "Tổng quan",
            "Khám phá dữ liệu",
            "So sánh 4 nguồn",
            "Chất lượng dữ liệu",
            "Dự đoán một mẫu",
            "Dự đoán hàng loạt",
            "Đánh giá mô hình",
            "Giải thích mô hình",
            "Nhãn gốc 0–4",
            "Xuất báo cáo",
        ],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.markdown("**Phạm vi dữ liệu**")
    st.sidebar.write("4 nguồn • 920 bản ghi • 13 thuộc tính")
    st.sidebar.caption("Nguồn: Cleveland, Hungary, Switzerland, Long Beach VA")
    st.sidebar.warning("Công cụ học tập, không dùng để chẩn đoán hoặc quyết định điều trị.")
    return page


def page_dashboard(data: pd.DataFrame, metadata: dict, metrics: dict):
    st.title("Tổng quan dữ liệu và mô hình")
    st.caption("Phiên bản sử dụng đủ bốn tệp processed có cấu trúc chung 13 thuộc tính.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng số mẫu", f"{len(data):,}")
    c2.metric("Thuộc tính đầu vào", len(FEATURES))
    c3.metric("Target 0", f"{int((data.target == 0).sum()):,}")
    c4.metric("Target 1", f"{int((data.target == 1).sum()):,}")

    st.subheader("Quy mô theo nguồn")
    left, right = st.columns([1.05, 1])
    counts = data.groupby("source").size().reindex(SOURCE_ORDER).reset_index(name="Số mẫu")
    with left:
        fig = px.bar(counts, x="source", y="Số mẫu", color="source", text="Số mẫu",
                     labels={"source": "Nguồn dữ liệu"}, title="Số bản ghi của từng nguồn")
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Số mẫu")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        target_counts = data["target"].value_counts().rename_axis("Target").reset_index(name="Số mẫu")
        target_counts["Nhóm"] = target_counts["Target"].map({0: "Không ghi nhận bệnh", 1: "Có ghi nhận bệnh"})
        fig = px.pie(target_counts, names="Nhóm", values="Số mẫu", hole=0.58,
                     title="Phân bố nhãn mục tiêu")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kết quả mô hình chính")
    if metrics:
        a, b, c, d, e = st.columns(5)
        a.metric("Mô hình được chọn", metadata.get("selected_model", metrics.get("selected_model_by_cv_accuracy", "—")))
        b.metric("Accuracy Test", metric_pct(metrics.get("accuracy")))
        c.metric("Precision lớp 1", metric_pct(metrics.get("precision_class_1")))
        d.metric("Recall lớp 1", metric_pct(metrics.get("recall_class_1")))
        e.metric("ROC-AUC", metric_pct(metrics.get("roc_auc")))
        st.caption(f"Tập Test có {metrics.get('test_samples', '—')} mẫu. Đây là kết quả thí nghiệm trên bộ dữ liệu hiện tại, không phải hiệu năng y khoa đã được xác nhận.")
    else:
        st.info("Chưa có kết quả huấn luyện. Chạy `python train_full_data.py` để tạo báo cáo và mô hình.")

    st.subheader("Quy trình xử lý")
    st.markdown("`4 nguồn → ghép dữ liệu → kiểm tra thiếu/giá trị đặc biệt → tạo target nhị phân → chia Train/Test theo nhóm → tiền xử lý → so sánh 5 thuật toán → dự đoán` ")
    st.info("Cột `source` được giữ để phân tích và đánh giá theo cơ sở; cột này không được đưa vào mô hình làm đặc trưng dự đoán.")


def page_explorer(data: pd.DataFrame):
    st.title("Khám phá dữ liệu")
    st.caption("Lọc, xem cấu trúc và phân tích 920 mẫu trước/sau khi tiền xử lý.")
    f1, f2 = st.columns(2)
    sources = f1.multiselect("Nguồn", SOURCE_ORDER, default=SOURCE_ORDER)
    targets = f2.multiselect("Nhãn Target", [0, 1], default=[0, 1], format_func=lambda x: target_text(x))
    filtered = data[data.source.isin(sources) & data.target.isin(targets)].copy()
    c1, c2, c3 = st.columns(3)
    c1.metric("Số dòng sau lọc", len(filtered))
    c2.metric("Số nguồn", filtered.source.nunique())
    c3.metric("Ô thiếu trong 13 thuộc tính", int(filtered[FEATURES].isna().sum().sum()))

    show_cols = st.multiselect("Cột hiển thị", ["source"] + FEATURES + ["num", "target"],
                               default=["source", "age", "sex", "cp", "trestbps", "chol", "thalach", "num", "target"])
    if not show_cols:
        show_cols = ["source"] + FEATURES[:5] + ["target"]
    display = filtered[show_cols].copy()
    if "target" in display:
        display["target_label"] = display["target"].map({0: "Không ghi nhận bệnh", 1: "Có ghi nhận bệnh"})
    st.dataframe(display, use_container_width=True, height=420)
    st.download_button("Tải CSV dữ liệu đang lọc", filtered.to_csv(index=False).encode("utf-8-sig"),
                       file_name="heart_disease_filtered.csv", mime="text/csv")

    st.subheader("Thống kê mô tả các biến số liên tục")
    st.dataframe(filtered[NUMERIC_FEATURES].describe().T, use_container_width=True)

    st.subheader("Phân bố một thuộc tính")
    feature = st.selectbox("Chọn thuộc tính", FEATURES, index=0, format_func=lambda x: f"{FEATURE_LABELS[x]} ({x})")
    if feature in NUMERIC_FEATURES:
        fig = px.histogram(filtered, x=feature, color="source", marginal="box", barmode="overlay",
                           opacity=0.65, title=f"Phân bố {FEATURE_LABELS[feature]}")
    else:
        tmp = filtered.assign(value=filtered[feature].fillna("Thiếu").astype(str))
        counts = tmp.groupby(["source", "value"], dropna=False).size().reset_index(name="Số mẫu")
        fig = px.bar(counts, x="value", y="Số mẫu", color="source", barmode="group",
                     title=f"Phân bố mã của {FEATURE_LABELS[feature]}")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Từ điển dữ liệu")
    dictionary = pd.DataFrame([{"Tên cột": c, "Ý nghĩa": FEATURE_INFO[c],
                                "Nhóm": "Số liên tục" if c in NUMERIC_FEATURES else "Phân loại/mã nhóm"}
                               for c in FEATURES])
    st.dataframe(dictionary, use_container_width=True, hide_index=True)


def page_sources(data: pd.DataFrame, raw_data: pd.DataFrame):
    st.title("So sánh bốn nguồn dữ liệu")
    audit = source_audit(data)
    st.subheader("Tóm tắt theo nguồn")
    st.dataframe(audit, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    target_share = (pd.crosstab(data.source, data.target, normalize="index")
                    .reindex(SOURCE_ORDER).fillna(0).reset_index())
    target_share_long = target_share.melt(id_vars="source", var_name="Target", value_name="Tỷ lệ")
    target_share_long["Lớp"] = target_share_long["Target"].map({0: "Target 0", 1: "Target 1"})
    with left:
        fig = px.bar(target_share_long, x="source", y="Tỷ lệ", color="Lớp", barmode="stack",
                     title="Tỷ lệ hai lớp theo từng nguồn", labels={"source": "Nguồn"},
                     text=target_share_long["Tỷ lệ"].map(lambda x: f"{x:.0%}"))
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        means = data.groupby("source")[NUMERIC_FEATURES].mean(numeric_only=True).reindex(SOURCE_ORDER).reset_index()
        chosen = st.selectbox("Chỉ số để so sánh", NUMERIC_FEATURES, index=2,
                              format_func=lambda x: f"{FEATURE_LABELS[x]} ({x})", key="source_numeric")
        fig = px.bar(means, x="source", y=chosen, color="source", title=f"Trung bình {FEATURE_LABELS[chosen]}")
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Bản đồ tỷ lệ thiếu theo nguồn và thuộc tính")
    missing = data.groupby("source")[FEATURES].apply(lambda x: x.isna().mean() * 100).reindex(SOURCE_ORDER)
    fig = px.imshow(missing, text_auto=".1f", aspect="auto", color_continuous_scale="Reds",
                    labels={"x": "Thuộc tính", "y": "Nguồn", "color": "% thiếu"},
                    title="Tỷ lệ giá trị thiếu (%)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Kiểm tra mô hình trên nguồn chưa từng thấy")
    logo = read_csv_if_exists(str(OUT_DIR / "leave_one_source_out.csv"))
    if not logo.empty:
        st.dataframe(logo.style.format({"Accuracy": "{:.2%}", "F1 lớp 1": "{:.2%}", "ROC-AUC": "{:.2%}"}),
                     use_container_width=True, hide_index=True)
        fig = px.bar(logo, x="Nguồn kiểm tra chưa từng thấy", y="Accuracy", color="Nguồn kiểm tra chưa từng thấy",
                     title="Leave-One-Source-Out – Accuracy theo nguồn")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Mỗi lượt huấn luyện dùng ba nguồn và kiểm tra trên nguồn còn lại. Đây là đánh giá khó hơn phép chia ngẫu nhiên, không đồng nghĩa mô hình đã được xác nhận trên bệnh viện mới.")
    else:
        st.info("Chưa có kết quả Leave-One-Source-Out. Chạy train_full_data.py để tạo.")


def page_quality(data: pd.DataFrame, raw_data: pd.DataFrame):
    st.title("Kiểm tra chất lượng dữ liệu")
    total_cells = len(data) * len(FEATURES)
    missing_cells = int(data[FEATURES].isna().sum().sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số ô đầu vào", f"{total_cells:,}")
    c2.metric("Ô thiếu sau quy tắc làm sạch", f"{missing_cells:,}")
    c3.metric("Tỷ lệ thiếu", f"{missing_cells / total_cells:.2%}")
    c4.metric("Dòng có ít nhất 1 ô thiếu", f"{int(data[FEATURES].isna().any(axis=1).sum()):,}")

    st.subheader("Thiếu dữ liệu theo thuộc tính")
    audit = feature_audit(data)
    st.dataframe(audit.style.format({"Tỷ lệ thiếu (%)": "{:.2f}%"}), use_container_width=True, hide_index=True)
    fig = px.bar(audit.sort_values("Tỷ lệ thiếu (%)"), x="Tỷ lệ thiếu (%)", y="Thuộc tính", orientation="h",
                 color="Tỷ lệ thiếu (%)", title="Tỷ lệ thiếu theo thuộc tính")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Giá trị 0 được xem là dấu hiệu chưa có phép đo")
    sentinel_rows = []
    for source in SOURCE_ORDER:
        raw_part = raw_data[raw_data.source == source]
        sentinel_rows.append({
            "Nguồn": source,
            "chol = 0 trong tệp gốc": int((raw_part.chol == 0).sum()),
            "trestbps = 0 trong tệp gốc": int((raw_part.trestbps == 0).sum()),
        })
    sentinel = pd.DataFrame(sentinel_rows)
    st.dataframe(sentinel, use_container_width=True, hide_index=True)
    st.info("Quy tắc hiện tại: chol = 0 ở Switzerland và Long Beach VA; trestbps = 0 ở Long Beach VA được chuyển thành thiếu. Đây là quy tắc làm sạch dựa trên kiểm tra tệp và tính hợp lý của phép đo, cần được ghi rõ trong báo cáo.")

    st.subheader("Bản ghi trùng khớp hoàn toàn cần rà soát")
    dup = read_csv_if_exists(str(OUT_DIR / "exact_duplicate_rows_to_review.csv"))
    if dup.empty:
        st.success("Không có bản ghi trùng khớp theo tiêu chí kiểm tra hiện tại.")
    else:
        st.write(f"Có {len(dup)} dòng thuộc nhóm trùng khớp hoàn toàn theo cùng nguồn, 13 thuộc tính và num. Các dòng được giữ lại vì dữ liệu không có mã bệnh nhân để xác nhận chúng có phải cùng người hay không.")
        st.dataframe(dup, use_container_width=True, hide_index=True)
        st.download_button("Tải danh sách dòng trùng để rà soát", dup.to_csv(index=False).encode("utf-8-sig"),
                           file_name="duplicate_rows_review.csv", mime="text/csv")

    st.subheader("Quy trình xử lý thiếu trong Pipeline")
    st.markdown("- Biến số liên tục: điền trung vị, thêm cờ missing indicator và chuẩn hóa StandardScaler.\n- Biến phân loại: điền giá trị phổ biến nhất, thêm cờ thiếu và One-Hot Encoding.\n- Tham số xử lý được học trong từng fold huấn luyện, không fit trên tập Test.")
    st.warning("Điền giá trị chỉ giúp mô hình xử lý được dữ liệu thiếu; nó không khôi phục phép đo gốc. Đặc biệt ca, thal và slope thiếu nhiều nên cần thận trọng khi diễn giải.")


def page_prediction(data: pd.DataFrame, models: dict[str, Any], meta: dict[str, Any]):
    st.title("Dự đoán một mẫu")
    if not models:
        st.error("Chưa tìm thấy mô hình. Chạy `python train_full_data.py` trước.")
        return
    model_name = st.selectbox("Chọn thuật toán", list(models.keys()),
                              index=list(models.keys()).index(meta.get("selected_model"))
                              if meta.get("selected_model") in models else 0)
    model = models[model_name]
    med = data[NUMERIC_FEATURES].median(numeric_only=True)
    modes = {c: data[c].mode(dropna=True).iloc[0] if not data[c].mode(dropna=True).empty else 0
             for c in CATEGORICAL_FEATURES}

    st.caption("Nhập đúng mã dữ liệu. Có thể đánh dấu chưa ghi nhận đối với từng thuộc tính; Pipeline sẽ xử lý thiếu theo cấu hình huấn luyện.")
    with st.form("single_prediction_form"):
        left, right = st.columns(2)
        values: dict[str, Any] = {}
        with left:
            values["age"] = st.number_input("Tuổi – age", min_value=1, max_value=110, value=int(med.get("age", 54)))
            values["sex"] = st.selectbox("Giới tính – sex", [1, 0], index=0,
                                         format_func=lambda v: "Nam (1)" if v == 1 else "Nữ (0)")
            values["cp"] = st.selectbox("Loại đau ngực – cp", [1, 2, 3, 4], index=3,
                                        format_func=lambda v: {1:"1 – Điển hình",2:"2 – Không điển hình",3:"3 – Không phải kiểu đau thắt ngực",4:"4 – Không triệu chứng"}[v])
            miss_trest = st.checkbox("Chưa ghi nhận huyết áp lúc nghỉ", key="miss_trest")
            values["trestbps"] = np.nan if miss_trest else st.number_input("Huyết áp – trestbps (mmHg)", min_value=1.0, max_value=300.0, value=float(med.get("trestbps",130)))
            miss_chol = st.checkbox("Chưa ghi nhận cholesterol", key="miss_chol")
            values["chol"] = np.nan if miss_chol else st.number_input("Cholesterol – chol (mg/dl)", min_value=1.0, max_value=1000.0, value=float(med.get("chol",240)))
            fbs = st.selectbox("Đường huyết lúc đói – fbs", ["Chưa ghi nhận", 0, 1], index=1,
                               format_func=lambda v: "Chưa ghi nhận" if v == "Chưa ghi nhận" else ("Không (0)" if v == 0 else "Có (1)"))
            values["fbs"] = np.nan if fbs == "Chưa ghi nhận" else fbs
            restecg = st.selectbox("Điện tâm đồ lúc nghỉ – restecg", ["Chưa ghi nhận", 0, 1, 2], index=1,
                                   format_func=lambda v: "Chưa ghi nhận" if v == "Chưa ghi nhận" else str(v))
            values["restecg"] = np.nan if restecg == "Chưa ghi nhận" else restecg
        with right:
            miss_thalach = st.checkbox("Chưa ghi nhận nhịp tim tối đa", key="miss_thalach")
            values["thalach"] = np.nan if miss_thalach else st.number_input("Nhịp tim tối đa – thalach", min_value=1.0, max_value=300.0, value=float(med.get("thalach",140)))
            exang = st.selectbox("Đau khi gắng sức – exang", ["Chưa ghi nhận", 0, 1], index=1,
                                 format_func=lambda v: "Chưa ghi nhận" if v == "Chưa ghi nhận" else ("Không (0)" if v == 0 else "Có (1)"))
            values["exang"] = np.nan if exang == "Chưa ghi nhận" else exang
            miss_oldpeak = st.checkbox("Chưa ghi nhận oldpeak", key="miss_oldpeak")
            values["oldpeak"] = np.nan if miss_oldpeak else st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, value=float(med.get("oldpeak",0.5)), step=0.1)
            slope = st.selectbox("Độ dốc – slope", ["Chưa ghi nhận", 1, 2, 3], index=2)
            values["slope"] = np.nan if slope == "Chưa ghi nhận" else slope
            ca = st.selectbox("Số mạch máu chính – ca", ["Chưa ghi nhận", 0, 1, 2, 3], index=1)
            values["ca"] = np.nan if ca == "Chưa ghi nhận" else ca
            thal = st.selectbox("Mã Thal – thal", ["Chưa ghi nhận", 3, 6, 7], index=1)
            values["thal"] = np.nan if thal == "Chưa ghi nhận" else thal
        submitted = st.form_submit_button("Thực hiện dự đoán", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([{c: values[c] for c in FEATURES}], columns=FEATURES)
        observed_pct = float(input_df.notna().sum(axis=1).iloc[0] / len(FEATURES) * 100)
        result = predict_frame(model, input_df)
        pred = int(result["Dự đoán"].iloc[0])
        st.divider()
        st.subheader("Kết quả đầu ra của mô hình")
        if pred == 1:
            st.warning("Mô hình xếp mẫu vào lớp 1 – Có ghi nhận bệnh trong nhãn dữ liệu.")
        else:
            st.success("Mô hình xếp mẫu vào lớp 0 – Không ghi nhận bệnh trong nhãn dữ liệu.")
        a, b, c = st.columns(3)
        a.metric("Thuật toán", model_name)
        b.metric("Tỷ lệ thuộc tính có dữ liệu", f"{observed_pct:.1f}%")
        p1 = float(result["Điểm mô hình cho lớp 1"].iloc[0]) if "Điểm mô hình cho lớp 1" in result else np.nan
        c.metric("Điểm mô hình cho lớp 1", f"{p1:.1%}" if np.isfinite(p1) else "Không có")
        if np.isfinite(p1):
            fig = go.Figure(go.Bar(x=["Target 0", "Target 1"], y=[1-p1, p1],
                                   marker_color=["#16A34A", "#D97706"], text=[f"{1-p1:.1%}",f"{p1:.1%}"], textposition="auto"))
            fig.update_layout(title="Điểm đầu ra của mô hình", yaxis_tickformat=".0%", yaxis_range=[0,1], showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(input_df.T.rename(columns={0:"Giá trị nhập"}), use_container_width=True)
        st.info("Điểm xác suất là đầu ra của thuật toán trên dữ liệu này; chưa được hiệu chỉnh và xác nhận như xác suất lâm sàng. Đây không phải chẩn đoán hoặc mức độ bệnh.")
        if observed_pct < 100:
            st.warning("Một hoặc nhiều thuộc tính chưa được ghi nhận. Pipeline đã điền giá trị theo quy tắc học từ tập Train; kết quả có thể thay đổi do thông tin đầu vào chưa đầy đủ.")
        with st.expander("So sánh dự đoán của tất cả thuật toán đã huấn luyện"):
            comparisons = []
            for name, candidate in models.items():
                pred_i = int(candidate.predict(input_df)[0])
                probability = candidate.predict_proba(input_df)[0]
                classes = list(candidate.classes_)
                p_class_1 = float(probability[classes.index(1)]) if 1 in classes else np.nan
                comparisons.append({"Mô hình": name, "Nhãn": target_text(pred_i), "Điểm Target 1": p_class_1})
            st.dataframe(pd.DataFrame(comparisons).style.format({"Điểm Target 1":"{:.1%}"}), use_container_width=True, hide_index=True)


DEMO_DIR = ROOT / "demo_data"


def page_batch_prediction(models: dict[str, Any], data: pd.DataFrame):
    st.title("Dự đoán hàng loạt từ CSV/Excel")
    st.caption("Dự đoán cho nhiều bệnh nhân cùng lúc: kiểm tra dữ liệu đầu vào → dự đoán bằng 5 mô hình → "
               "đối chiếu với nhãn thực tế (nếu có) → so sánh với dữ liệu huấn luyện → tải kết quả.")
    if not models:
        st.error("Chưa có mô hình. Chạy `python train_full_data.py` trước.")
        return

    # ---------------- Bước 1: chuẩn bị và chọn tệp ----------------
    st.subheader("Bước 1 – Chuẩn bị tệp dữ liệu")
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("Tệp cần **13 cột thuộc tính** đúng tên như bảng quy tắc. Có thể thêm cột `ma_bn` (mã bệnh nhân), "
                    "`ghi_chu`, và cột **`target`** (0/1) hoặc `num` (0–4) nếu muốn đối chiếu với nhãn thực tế. "
                    "Ô chưa đo để trống.")
        tpl = bp.template_frame()
        d1, d2 = st.columns(2)
        d1.download_button("Tải mẫu CSV (có 3 dòng ví dụ)", tpl.to_csv(index=False).encode("utf-8-sig"),
                           file_name="mau_du_lieu_du_doan_13_thuoc_tinh.csv", mime="text/csv",
                           use_container_width=True)
        d2.download_button("Tải mẫu Excel (kèm quy tắc)",
                           excel_bytes({"Du_lieu": tpl, "Quy_tac": bp.rules_frame()}),
                           file_name="mau_du_lieu_du_doan_13_thuoc_tinh.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
    with c2:
        with st.expander("Quy tắc giá trị hợp lệ của 13 cột", expanded=False):
            st.dataframe(bp.rules_frame(), use_container_width=True, hide_index=True)

    source_mode = st.radio("Nguồn dữ liệu", ["Tải tệp của tôi lên", "Dùng tệp demo có sẵn"], horizontal=True)
    raw_bytes, file_name = None, None
    if source_mode == "Tải tệp của tôi lên":
        uploaded = st.file_uploader("Chọn tệp CSV hoặc Excel (.xlsx)", type=["csv", "xlsx"])
        if uploaded is not None:
            raw_bytes, file_name = uploaded.getvalue(), uploaded.name
    else:
        demo_files = sorted(DEMO_DIR.glob("*.csv")) + sorted(DEMO_DIR.glob("*.xlsx")) if DEMO_DIR.exists() else []
        if not demo_files:
            st.info("Chưa có thư mục demo_data/ hoặc thư mục trống.")
        else:
            chosen = st.selectbox("Chọn tệp demo", demo_files, format_func=lambda p: p.name)
            raw_bytes, file_name = chosen.read_bytes(), chosen.name

    if raw_bytes is None:
        st.info("Chọn một tệp để bắt đầu.")
        return

    try:
        frame, read_info = bp.read_table(raw_bytes, file_name)
        x, issues, status = bp.validate_frame(frame)
    except Exception as exc:
        st.error(f"Không thể xử lý tệp: {exc}")
        st.caption("Kiểm tra tên 13 cột (age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal).")
        return
    if frame.empty:
        st.warning("Tệp không có dòng dữ liệu.")
        return
    y_true, label_col = bp.parse_labels(frame)
    id_col = bp.find_column(frame, bp.ID_CANDIDATES)
    st.caption(f"Đã đọc **{file_name}** · " + " · ".join(f"{k}: {v}" for k, v in read_info.items())
               + f" · {frame.shape[0]} dòng, {frame.shape[1]} cột"
               + (f" · cột nhãn: `{label_col}`" if label_col else " · không có cột nhãn"))

    # ---------------- Bước 2: dự đoán ----------------
    st.subheader("Bước 2 – Chọn mô hình")
    m1, m2 = st.columns([2, 1])
    names = list(models.keys())
    default_idx = names.index("Random Forest") if "Random Forest" in names else 0
    model_name = m1.selectbox("Mô hình chính", names, index=default_idx, key="batch_model")
    compare_all = m2.checkbox("So sánh thêm cả 5 mô hình", value=True)
    result = bp.predict_batch(models, model_name, x, status, compare_all=compare_all)

    n_rows = len(frame)
    n_pred = int(status["Được dự đoán"].sum())
    n_err = int((issues["Mức"] == "Lỗi").sum()) if not issues.empty else 0
    n1 = int((result["Dự đoán"] == 1).sum())
    n_review = int((result["Cần xem xét"] == "Có").sum())
    k = st.columns(5)
    k[0].metric("Số dòng trong tệp", n_rows)
    k[1].metric("Dòng được dự đoán", n_pred, delta=(f"-{n_rows - n_pred} bỏ qua" if n_rows > n_pred else None),
                delta_color="inverse")
    k[2].metric("Ô lỗi đã xử lý", n_err)
    k[3].metric("Dự đoán lớp 1", f"{n1} / {n_pred}")
    k[4].metric("Ca cần xem xét", n_review)

    extra_cols = [c for c in frame.columns if c not in bp.FEATURES and c != id_col]
    display = pd.concat([status[["Mã", "Độ đầy đủ (%)", "Độ tin cậy dữ liệu"]], result], axis=1)
    if label_col:
        display.insert(1, "Nhãn thực tế", y_true.map({0: "0", 1: "1"}).fillna("—"))
    for pos, c in enumerate([c for c in extra_cols if c not in ("target", "num", label_col)][:3]):
        display.insert(1 + pos, c, frame[c].values)
    table_h = min(38 + 35 * len(display), 760)

    tab_names = ["Kiểm tra dữ liệu", "Kết quả dự đoán", "So sánh 5 mô hình", "Đối chiếu nhãn thực tế",
                 "So với dữ liệu huấn luyện", "Chi tiết từng ca", "Tải kết quả"]
    tabs = st.tabs(tab_names)

    # ----- Tab 1: kiểm tra dữ liệu -----
    with tabs[0]:
        st.markdown("Ứng dụng kiểm tra **từng ô** trước khi dự đoán: ô không phải số, mã ngoài danh sách cho phép, "
                    "giá trị ngoài khoảng hợp lý, số 0 ở `chol`/`trestbps` (giống quy tắc khi huấn luyện), dòng trống "
                    "và dòng trùng. Ô lỗi được chuyển thành *thiếu* để Pipeline điền giá trị, không làm hỏng cả tệp.")
        if issues.empty:
            st.success("Không phát hiện vấn đề nào trong tệp.")
        else:
            a, b = st.columns([1, 1])
            lvl = issues["Mức"].value_counts().reindex(["Lỗi", "Cảnh báo", "Thông tin"]).fillna(0).astype(int)
            a.markdown(f"**{len(issues)} vấn đề** · Lỗi: {lvl['Lỗi']} · Cảnh báo: {lvl['Cảnh báo']} · Thông tin: {lvl['Thông tin']}")
            by_col = issues[issues["Cột"] != "(cả dòng)"].groupby("Cột").size().reset_index(name="Số vấn đề")
            if not by_col.empty:
                fig = px.bar(by_col.sort_values("Số vấn đề"), x="Số vấn đề", y="Cột", orientation="h",
                             title="Số vấn đề theo cột", height=max(240, 120 + 40 * len(by_col)))
                fig.update_yaxes(type="category", tickmode="linear")
                b.plotly_chart(fig, use_container_width=True)
            st.dataframe(issues, use_container_width=True, hide_index=True)
        comp = status["Độ tin cậy dữ liệu"].value_counts().reset_index()
        comp.columns = ["Độ tin cậy dữ liệu", "Số dòng"]
        st.markdown("**Độ đầy đủ của từng dòng** – Đầy đủ: 13/13 thuộc tính · Khá: ≥ 70% · Thấp: < 70% · dòng trống không được dự đoán.")
        st.dataframe(comp, use_container_width=False, hide_index=True)

    # ----- Tab 2: kết quả dự đoán -----
    with tabs[1]:
        if n_pred == 0:
            st.warning("Không có dòng nào đủ dữ liệu để dự đoán.")
        else:
            pred_part = result[result["Dự đoán"].notna()]
            g1, g2 = st.columns(2)
            fig = px.histogram(pred_part, x="Điểm lớp 1", nbins=20, range_x=[0, 1],
                               title=f"Phân bố điểm lớp 1 – {model_name}", labels={"count": "Số ca"})
            fig.update_layout(yaxis_title="Số ca")
            fig.add_vline(x=0.5, line_dash="dash", annotation_text="Ngưỡng 0,5")
            g1.plotly_chart(fig, use_container_width=True)
            grp = pred_part["Nhóm điểm"].value_counts().reindex(bp.SCORE_LABELS).fillna(0).reset_index()
            grp.columns = ["Nhóm điểm", "Số ca"]
            fig = px.bar(grp, x="Nhóm điểm", y="Số ca", color="Nhóm điểm", text="Số ca", title="Số ca theo nhóm điểm",
                         color_discrete_sequence=["#16A34A", "#F59E0B", "#DC2626"])
            fig.update_layout(showlegend=False)
            g2.plotly_chart(fig, use_container_width=True)
            only = st.multiselect("Lọc theo nhóm điểm", bp.SCORE_LABELS, default=bp.SCORE_LABELS)
            view = display[display["Nhóm điểm"].isin(only) | display["Dự đoán"].isna()]
            cols = [c for c in view.columns if (not c.startswith("Điểm ") or c == "Điểm lớp 1") and c != "Dự đoán"]
            st.dataframe(view[cols].style.format({"Điểm lớp 1": "{:.1%}", "Độ đầy đủ (%)": "{:.0f}%",
                                                  "Số mô hình chọn lớp 1": "{:.0f}"}, na_rep="—")
                         .background_gradient(subset=["Điểm lớp 1"], cmap="RdYlGn_r", vmin=0, vmax=1),
                         use_container_width=True, hide_index=True, height=table_h)
            st.caption("Điểm lớp 1 là đầu ra của mô hình trên dữ liệu học tập, chưa hiệu chuẩn thành xác suất lâm sàng. "
                       "'Cần xem xét' = điểm 0,4–0,6 hoặc các mô hình không thống nhất.")

    # ----- Tab 3: so sánh 5 mô hình -----
    with tabs[2]:
        score_cols = [c for c in result.columns if c.startswith("Điểm ") and c != "Điểm lớp 1"]
        if not score_cols:
            st.info("Bật 'So sánh thêm cả 5 mô hình' ở Bước 2 để xem phần này.")
        elif n_pred:
            part = pd.concat([status[["Mã"]], result], axis=1)[result["Dự đoán"].notna()]
            agree = part["Đồng thuận"].value_counts().reset_index()
            agree.columns = ["Mức đồng thuận", "Số ca"]
            s1, s2 = st.columns([1, 2])
            s1.dataframe(agree, use_container_width=True, hide_index=True)
            rate = pd.DataFrame({"Mô hình": [c.replace("Điểm ", "") for c in score_cols],
                                 "Tỷ lệ dự đoán lớp 1": [(part[c] >= 0.5).mean() for c in score_cols]})
            fig = px.bar(rate, x="Mô hình", y="Tỷ lệ dự đoán lớp 1", color="Mô hình", text_auto=".0%",
                         title="Tỷ lệ ca được mỗi mô hình xếp vào lớp 1")
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            fig.update_layout(showlegend=False)
            s2.plotly_chart(fig, use_container_width=True)
            heat = part.set_index("Mã")[score_cols].rename(columns=lambda c: c.replace("Điểm ", ""))
            fig = px.imshow(heat, text_auto=".2f", aspect="auto", color_continuous_scale="RdYlGn_r", zmin=0, zmax=1,
                            title="Điểm lớp 1 của từng mô hình cho từng ca", height=max(320, 26 * len(heat) + 120))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Ca mà 5 mô hình cùng đồng ý thường rõ ràng; ca 'Không thống nhất' là ca khó, nên được xem kỹ hơn.")

    # ----- Tab 4: đối chiếu nhãn -----
    with tabs[3]:
        if y_true is None:
            st.info("Tệp không có cột `target` (0/1) hoặc `num` (0–4), nên không thể đối chiếu. "
                    "Thêm cột này vào tệp nếu bạn đã biết kết quả thực tế của các ca.")
        else:
            ev = bp.evaluate(y_true, result["Dự đoán"], result["Điểm lớp 1"])
            st.markdown(f"Đối chiếu **{ev['n']} ca** có cả nhãn thực tế và dự đoán (cột nhãn: `{label_col}`), mô hình **{model_name}**.")
            e = st.columns(5)
            for col_, key in zip(e, ["Accuracy", "Precision lớp 1", "Recall lớp 1", "F1 lớp 1", "ROC-AUC"]):
                col_.metric(key, metric_pct(ev[key]))
            q1, q2 = st.columns([1, 1])
            fig = px.imshow(ev["cm"], text_auto=True, x=["Dự đoán 0", "Dự đoán 1"], y=["Thực tế 0", "Thực tế 1"],
                            color_continuous_scale="Blues", title="Ma trận nhầm lẫn trên tệp này")
            q1.plotly_chart(fig, use_container_width=True)
            score_cols = [c for c in result.columns if c.startswith("Điểm ") and c != "Điểm lớp 1"]
            if score_cols:
                rows_ = []
                for c in score_cols:
                    pr = (result[c] >= 0.5).astype(float).where(result[c].notna())
                    r = bp.evaluate(y_true, pr, result[c])
                    rows_.append({"Mô hình": c.replace("Điểm ", ""), "Accuracy": r["Accuracy"],
                                  "Recall lớp 1": r["Recall lớp 1"], "ROC-AUC": r["ROC-AUC"]})
                cmp = pd.DataFrame(rows_).sort_values("Accuracy", ascending=False)
                q2.markdown("**Cả 5 mô hình trên cùng tệp**")
                q2.dataframe(cmp.style.format({"Accuracy": "{:.2%}", "Recall lớp 1": "{:.2%}", "ROC-AUC": "{:.2%}"}),
                             use_container_width=True, hide_index=True)
            wrong = display[(y_true.notna()) & result["Dự đoán"].notna() & (y_true != result["Dự đoán"])].copy()
            wrong.insert(1, "Loại sai", np.where(y_true[wrong.index] == 1, "Bỏ sót (thực tế 1, đoán 0)",
                                                 "Báo nhầm (thực tế 0, đoán 1)"))
            ok = (y_true == result["Dự đoán"]).where(y_true.notna() & result["Dự đoán"].notna())
            if "Đồng thuận" in result:
                by_ag = (pd.DataFrame({"Mức đồng thuận của 5 mô hình": result["Đồng thuận"], "Đúng": ok}).dropna()
                         .groupby("Mức đồng thuận của 5 mô hình")["Đúng"].agg(["size", "mean"]).reset_index())
                by_ag.columns = ["Mức đồng thuận của 5 mô hình", "Số ca", "Accuracy của mô hình chính"]
                st.markdown("**Độ chính xác theo mức đồng thuận** – kiểm chứng ý nghĩa của cột 'Cần xem xét'")
                st.dataframe(by_ag.style.format({"Accuracy của mô hình chính": "{:.2%}"}),
                             use_container_width=False, hide_index=True)
            if "source" in frame.columns:
                by_src = (pd.DataFrame({"Nguồn": frame["source"], "Đúng": ok}).dropna()
                          .groupby("Nguồn")["Đúng"].agg(["size", "sum", "mean"]).reset_index())
                by_src.columns = ["Nguồn", "Số ca", "Đoán đúng", "Accuracy"]
                st.markdown("**Kết quả theo cột `source` trong tệp**")
                st.dataframe(by_src.style.format({"Accuracy": "{:.2%}", "Đoán đúng": "{:.0f}"}),
                             use_container_width=False, hide_index=True)
            st.markdown(f"**Các ca dự đoán sai: {len(wrong)}** "
                        f"(bỏ sót: {int((y_true[wrong.index] == 1).sum())}, báo nhầm: {int((y_true[wrong.index] == 0).sum())})")
            wcols = ["Mã", "Loại sai", "Nhãn thực tế", "Điểm lớp 1", "Độ đầy đủ (%)"] + \
                    [c for c in ("source", "ghi_chu") if c in wrong.columns or c in frame.columns]
            for c in ("source", "ghi_chu"):
                if c in frame.columns and c not in wrong.columns:
                    wrong[c] = frame.loc[wrong.index, c]
            st.dataframe(wrong[wcols].style.format({"Điểm lớp 1": "{:.1%}", "Độ đầy đủ (%)": "{:.0f}%"}),
                         use_container_width=True, hide_index=True)

    # ----- Tab 5: so với dữ liệu huấn luyện -----
    with tabs[4]:
        st.markdown("So sánh tệp vừa tải với **920 mẫu đã dùng để huấn luyện**. Giá trị nằm ngoài khoảng mô hình đã học, "
                    "hoặc tỷ lệ thiếu khác nhiều, là dấu hiệu kết quả có thể kém tin cậy hơn.")
        drift = bp.compare_with_training(x, data)
        for c in ["TB file", "TB huấn luyện"]:
            drift[c] = drift[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
        st.dataframe(drift.style.format({"Thiếu trong file (%)": "{:.1f}%", "Thiếu khi huấn luyện (%)": "{:.1f}%"})
                     .background_gradient(subset=["Số giá trị ngoài khoảng đã học"], cmap="Oranges", vmin=0),
                     use_container_width=True, hide_index=True, height=38 + 35 * 13)
        feat = st.selectbox("Xem phân bố một thuộc tính số", bp.NUMERIC_FEATURES,
                            format_func=lambda c: f"{FEATURE_LABELS[c]} ({c})", key="batch_drift_feat")
        both = pd.concat([data[[feat]].assign(Nhóm="Dữ liệu huấn luyện (920)"),
                          x[[feat]].assign(Nhóm=f"Tệp tải lên ({n_rows})")])
        fig = px.histogram(both, x=feat, color="Nhóm", barmode="overlay", histnorm="percent", opacity=0.6,
                           title=f"{FEATURE_LABELS[feat]}: tệp tải lên so với dữ liệu huấn luyện")
        st.plotly_chart(fig, use_container_width=True)

    # ----- Tab 6: chi tiết từng ca -----
    with tabs[5]:
        options = list(status.index[status["Được dự đoán"]])
        if not options:
            st.info("Không có ca nào được dự đoán.")
        else:
            idx = st.selectbox("Chọn ca", options, format_func=lambda i: f"{status.at[i, 'Mã']} – "
                               f"{result.at[i, 'Nhãn dự đoán']} – điểm {result.at[i, 'Điểm lớp 1']:.1%}")
            med = data[bp.FEATURES].median()
            detail = pd.DataFrame({
                "Thuộc tính": [f"{FEATURE_LABELS[c]} ({c})" for c in bp.FEATURES],
                "Giá trị nhập": ["(trống)" if pd.isna(frame.at[idx, c]) else frame.at[idx, c] for c in bp.FEATURES],
                "Giá trị dùng để dự đoán": ["thiếu → Pipeline điền" if pd.isna(x.at[idx, c]) else f"{x.at[idx, c]:g}"
                                            for c in bp.FEATURES],
                "Trung vị huấn luyện": [f"{med[c]:g}" for c in bp.FEATURES],
            })
            d1, d2 = st.columns([3, 2])
            d1.dataframe(detail.astype(str), use_container_width=True, hide_index=True, height=38 + 35 * 13)
            score_cols = [c for c in result.columns if c.startswith("Điểm ") and c != "Điểm lớp 1"]
            if score_cols:
                sc = pd.DataFrame({"Mô hình": [c.replace("Điểm ", "") for c in score_cols],
                                   "Điểm lớp 1": [result.at[idx, c] for c in score_cols]})
                fig = px.bar(sc, x="Điểm lớp 1", y="Mô hình", orientation="h", text_auto=".1%", range_x=[0, 1],
                             title="Điểm của 5 mô hình cho ca này")
                fig.add_vline(x=0.5, line_dash="dash")
                d2.plotly_chart(fig, use_container_width=True)
            row_issues = issues[issues["Dòng"] == idx + 1] if not issues.empty else issues
            if not row_issues.empty:
                st.warning("Ca này có vấn đề dữ liệu: " + "; ".join(f"{r['Cột']}: {r['Vấn đề']}" for _, r in row_issues.iterrows()))

    # ----- Tab 7: tải kết quả -----
    with tabs[6]:
        export = pd.concat([frame.reset_index(drop=True), display.drop(columns=["Mã"]).reset_index(drop=True)], axis=1)
        export = export.loc[:, ~export.columns.duplicated()]
        summary = pd.DataFrame([
            {"Mục": "Tệp", "Giá trị": file_name}, {"Mục": "Mô hình chính", "Giá trị": model_name},
            {"Mục": "Số dòng", "Giá trị": n_rows}, {"Mục": "Dòng được dự đoán", "Giá trị": n_pred},
            {"Mục": "Dự đoán lớp 1", "Giá trị": n1}, {"Mục": "Ca cần xem xét", "Giá trị": n_review},
            {"Mục": "Số vấn đề dữ liệu", "Giá trị": len(issues)},
        ])
        sheets = {"Ket_qua": export, "Kiem_tra_du_lieu": issues, "Tong_hop": summary,
                  "So_voi_huan_luyen": bp.compare_with_training(x, data)}
        st.download_button("Tải kết quả Excel (4 sheet)", excel_bytes(sheets),
                           file_name="ket_qua_du_doan_hang_loat.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary", use_container_width=True)
        st.download_button("Tải kết quả CSV", export.to_csv(index=False).encode("utf-8-sig"),
                           file_name="ket_qua_du_doan_hang_loat.csv", mime="text/csv", use_container_width=True)
        st.caption("Sheet Ket_qua giữ nguyên dữ liệu gốc và thêm các cột dự đoán; Kiem_tra_du_lieu liệt kê mọi ô đã được xử lý.")


def page_model_evaluation(metrics: dict[str, Any]):
    st.title("Đánh giá và so sánh mô hình")
    comparison = read_csv_if_exists(str(OUT_DIR / "model_comparison.csv"))
    preds = test_predictions()
    logo = read_csv_if_exists(str(OUT_DIR / "leave_one_source_out.csv"))
    if metrics:
        a,b,c,d,e = st.columns(5)
        a.metric("Accuracy", metric_pct(metrics.get("accuracy")))
        b.metric("Precision lớp 1", metric_pct(metrics.get("precision_class_1")))
        c.metric("Recall lớp 1", metric_pct(metrics.get("recall_class_1")))
        d.metric("F1 lớp 1", metric_pct(metrics.get("f1_class_1")))
        e.metric("ROC-AUC", metric_pct(metrics.get("roc_auc")))
    else:
        st.warning("Chưa có kết quả. Chạy train_full_data.py để huấn luyện và đánh giá.")
        return

    st.subheader("So sánh 5 thuật toán qua 5-fold Cross-validation")
    if not comparison.empty:
        st.dataframe(comparison.style.format({c: "{:.2%}" for c in comparison.columns if "Accuracy" in c or "F1" in c or "ROC" in c}),
                     use_container_width=True, hide_index=True)
        metric_choice = st.selectbox("Chỉ số so sánh", ["CV Accuracy trung bình", "CV F1 trung bình", "CV ROC-AUC trung bình"])
        fig = px.bar(comparison.sort_values(metric_choice, ascending=False), x="Mô hình", y=metric_choice,
                     color="Mô hình", title=f"{metric_choice} theo thuật toán", text_auto=".1%")
        fig.update_yaxes(tickformat=".0%")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    if not preds.empty:
        st.subheader("Ma trận nhầm lẫn trên tập Test")
        cm = metrics.get("confusion_matrix", [[0,0],[0,0]])
        fig = px.imshow(cm, text_auto=True, x=["Dự đoán 0", "Dự đoán 1"], y=["Thực tế 0", "Thực tế 1"],
                        color_continuous_scale="Blues", aspect="auto", title="Confusion Matrix")
        st.plotly_chart(fig, use_container_width=True)
        st.subheader("Đường ROC trên tập Test")
        y_true = preds["target_actual"].astype(int)
        y_score = preds["score_target_1"].astype(float)
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_true, y_score)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC AUC = {metrics.get('roc_auc',0):.3f}"))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Đường ngẫu nhiên", line=dict(dash="dash")))
        fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                          xaxis_range=[0,1], yaxis_range=[0,1])
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Kết quả trên tập Test theo từng nguồn")
        rows = []
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        for source, part in preds.groupby("source"):
            rows.append({
                "Nguồn": source,
                "Số mẫu Test": len(part),
                "Accuracy": accuracy_score(part.target_actual, part.target_predicted),
                "Precision lớp 1": precision_score(part.target_actual, part.target_predicted, zero_division=0),
                "Recall lớp 1": recall_score(part.target_actual, part.target_predicted, zero_division=0),
                "F1 lớp 1": f1_score(part.target_actual, part.target_predicted, zero_division=0),
            })
        source_test = pd.DataFrame(rows)
        st.dataframe(source_test.style.format({c:"{:.2%}" for c in source_test.columns if c not in ["Nguồn","Số mẫu Test"]}),
                     use_container_width=True, hide_index=True)
        st.download_button("Tải dự đoán tập Test", preds.to_csv(index=False).encode("utf-8-sig"),
                           file_name="test_predictions_4_sources.csv", mime="text/csv")

    if not logo.empty:
        st.subheader("Leave-One-Source-Out")
        st.dataframe(logo.style.format({"Accuracy":"{:.2%}", "F1 lớp 1":"{:.2%}", "ROC-AUC":"{:.2%}"}),
                     use_container_width=True, hide_index=True)
        st.caption("Mỗi lượt bỏ một nguồn khỏi huấn luyện và chỉ kiểm tra trên nguồn bị bỏ. Kết quả giúp đánh giá khác biệt giữa các nguồn, không thay thế kiểm định độc lập bên ngoài.")


def page_explainability():
    st.title("Giải thích mô hình")
    st.write("Trang này cung cấp mức độ quan trọng toàn cục của từng thuộc tính, dựa trên permutation importance trên tập Test.")
    imp = read_csv_if_exists(str(OUT_DIR / "permutation_importance.csv"))
    if imp.empty:
        st.info("Chưa có permutation importance. Chạy lại `python train_full_data.py` để tạo.")
        return
    imp["Tên thuộc tính"] = imp["Thuộc tính"].map(FEATURE_LABELS).fillna(imp["Thuộc tính"])
    st.dataframe(imp, use_container_width=True, hide_index=True)
    fig = px.bar(imp.sort_values("Mức giảm ROC-AUC trung bình"),
                 x="Mức giảm ROC-AUC trung bình", y="Tên thuộc tính", orientation="h",
                 error_x="Độ lệch chuẩn", title="Permutation importance – mức giảm ROC-AUC khi xáo trộn thuộc tính")
    st.plotly_chart(fig, use_container_width=True)
    st.info("Giá trị càng lớn cho thấy việc xáo trộn thuộc tính đó làm giảm ROC-AUC nhiều hơn trên tập Test. Đây là mức độ phụ thuộc của mô hình vào thông tin đó, không chứng minh thuộc tính là nguyên nhân gây bệnh.")
    st.warning("Các thuộc tính ca và thal có tỷ lệ thiếu rất cao. Importance của chúng cần được đọc cùng với báo cáo chất lượng dữ liệu và không được diễn giải như kết luận y khoa.")


def page_original_labels(data: pd.DataFrame):
    st.title("Nhãn gốc num: khả năng mở rộng 0–4")
    st.write("Mô hình chính sử dụng cả bốn nguồn với nhãn nhị phân target. Trang này kiểm tra mức độ còn giữ được nhãn gốc num trong các tệp nguồn.")
    availability = data.groupby(["source", "num"]).size().rename("Số mẫu").reset_index()
    pivot = availability.pivot(index="source", columns="num", values="Số mẫu").fillna(0).astype(int).reindex(SOURCE_ORDER)
    st.subheader("Phân bố nhãn num gốc theo nguồn")
    st.dataframe(pivot, use_container_width=True)
    fig = px.bar(availability, x="source", y="Số mẫu", color="num", barmode="stack",
                 title="Nhãn num gốc trong từng nguồn", labels={"source":"Nguồn", "num":"num gốc"})
    st.plotly_chart(fig, use_container_width=True)

    hungary_labels = sorted(data.loc[data.source == "Hungary", "num"].dropna().unique().tolist())
    other_labels = sorted(data.loc[data.source != "Hungary", "num"].dropna().unique().tolist())
    st.markdown("**Khả năng phân loại nhiều lớp:**")
    st.write(f"Hungary processed hiện có nhãn: {hungary_labels}. Cleveland, Switzerland và Long Beach VA có các nhãn: {other_labels}.")
    st.warning("Không thể huấn luyện mô hình 5 lớp bằng cả bốn nguồn từ các tệp processed hiện tại vì nhãn Hungary chỉ có 0/1. Thử nghiệm 0–4 được tách riêng trên ba nguồn còn giữ mức nhãn gốc; không được gọi 0–4 là bốn giai đoạn lâm sàng.")

    if MULTI_METRICS_PATH.exists() and MULTI_MODEL_PATH.exists():
        mm = load_json(MULTI_METRICS_PATH)
        st.subheader("Kết quả thử nghiệm nhãn gốc 0–4 (ba nguồn)")
        a,b,c,d = st.columns(4)
        a.metric("Số mẫu", mm.get("n_samples", "—"))
        b.metric("CV Accuracy", metric_pct(mm.get("cv_accuracy_mean")))
        c.metric("Test Accuracy", metric_pct(mm.get("test_accuracy")))
        d.metric("Test Macro F1", metric_pct(mm.get("test_f1_macro")))
        st.dataframe(pd.DataFrame([{"Nhãn num": k, "Số mẫu": v} for k,v in mm.get("original_label_counts",{}).items()]),
                     use_container_width=True, hide_index=True)
        cm = mm.get("confusion_matrix", [])
        if cm:
            fig = px.imshow(cm, text_auto=True, x=[f"Dự đoán {i}" for i in range(5)],
                            y=[f"Thực tế {i}" for i in range(5)], aspect="auto",
                            color_continuous_scale="Blues", title="Ma trận nhầm lẫn – thử nghiệm 5 lớp")
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Đây là thử nghiệm khám phá, không phải mô hình chính. Kết quả class 4 có ít mẫu và Macro F1 thấp; không nên dùng làm kết luận mức độ bệnh.")
    else:
        st.info("Chưa có mô hình thử nghiệm. Có thể chạy `python train_multiclass_experiment.py` để tạo riêng mô hình 0–4 trên ba nguồn phù hợp.")
        if st.button("Chạy thử nghiệm nhãn gốc 0–4", type="secondary"):
            with st.spinner("Đang huấn luyện mô hình thử nghiệm trên ba nguồn có nhãn nhiều mức..."):
                proc = subprocess.run([sys.executable, str(ROOT / "train_multiclass_experiment.py")],
                                      cwd=ROOT, capture_output=True, text=True)
            if proc.returncode == 0:
                st.success("Đã hoàn thành thử nghiệm. Tải lại trang để xem kết quả.")
                st.code(proc.stdout[-5000:])
                st.rerun()
            else:
                st.error("Thử nghiệm không hoàn tất.")
                st.code((proc.stdout + "\n" + proc.stderr)[-7000:])


def page_export(data: pd.DataFrame, metrics: dict[str, Any]):
    st.title("Xuất báo cáo và dữ liệu")
    st.write("Tải dữ liệu đã chuẩn hóa, bảng kiểm toán, kết quả so sánh mô hình và các dự đoán để đưa vào báo cáo đồ án.")
    audit = source_audit(data)
    missing = feature_audit(data)
    comparison = read_csv_if_exists(str(OUT_DIR / "model_comparison.csv"))
    logo = read_csv_if_exists(str(OUT_DIR / "leave_one_source_out.csv"))
    imp = read_csv_if_exists(str(OUT_DIR / "permutation_importance.csv"))
    original = read_csv_if_exists(str(OUT_DIR / "original_label_availability.csv"))
    preds = test_predictions()
    metrics_df = pd.DataFrame([metrics]) if metrics else pd.DataFrame()

    report_sheets = {
        "Tong_quan_nguon": audit,
        "Thieu_theo_thuoc_tinh": missing,
        "So_sanh_mo_hinh": comparison,
        "Ket_qua_Test": metrics_df,
        "Leave_One_Source_Out": logo,
        "Permutation_Importance": imp,
        "Nhan_num_goc": original,
        "Du_doan_Test": preds,
        "Du_lieu_920_mau": data,
    }
    st.download_button("Tải báo cáo Excel tổng hợp", excel_bytes(report_sheets),
                       file_name="Bao_cao_Heart_Disease_4_Nguon.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       type="primary", use_container_width=True)
    st.download_button("Tải toàn bộ dữ liệu 4 nguồn đã làm sạch", data.to_csv(index=False).encode("utf-8-sig"),
                       file_name="Heart_Disease_920_mau_4_nguon.csv", mime="text/csv",
                       use_container_width=True)
    if not preds.empty:
        st.download_button("Tải dự đoán Test", preds.to_csv(index=False).encode("utf-8-sig"),
                           file_name="test_predictions_4_sources.csv", mime="text/csv")

    st.subheader("Các tệp đầu ra được tạo bởi huấn luyện")
    artifacts = [
        "source_data_audit.csv", "feature_missing_audit.csv", "exact_duplicate_rows_to_review.csv",
        "model_comparison.csv", "test_metrics.json", "test_predictions.csv",
        "leave_one_source_out.csv", "permutation_importance.csv", "original_label_availability.csv",
        "combined_cleaned_dataset.csv", "confusion_matrix.png", "roc_curve.png",
    ]
    for item in artifacts:
        p = OUT_DIR / item
        st.write(("✅ " if p.exists() else "⬜ ") + item)

    st.caption("Báo cáo Excel gồm bảng dữ liệu tổng hợp. Với bộ dữ liệu lớn hơn, nên dùng CSV để trao đổi dữ liệu; Excel phù hợp cho bảng kết quả và kiểm toán.")


def main():
    try:
        data = get_data(cleaned=True)
        raw_data = get_data(cleaned=False)
    except Exception as exc:
        st.error(f"Không thể đọc đủ bốn nguồn dữ liệu: {exc}")
        st.info("Kiểm tra thư mục `heart+disease/` có đủ processed.cleveland.data, processed.hungarian.data, processed.switzerland.data và processed.va.data.")
        st.stop()
    models = get_models()
    metadata = load_json(META_PATH)
    metrics = load_json(OUT_DIR / "test_metrics.json")
    page = sidebar_navigation()

    if page == "Tổng quan":
        page_dashboard(data, metadata, metrics)
    elif page == "Khám phá dữ liệu":
        page_explorer(data)
    elif page == "So sánh 4 nguồn":
        page_sources(data, raw_data)
    elif page == "Chất lượng dữ liệu":
        page_quality(data, raw_data)
    elif page == "Dự đoán một mẫu":
        page_prediction(data, models, metadata)
    elif page == "Dự đoán hàng loạt":
        page_batch_prediction(models, data)
    elif page == "Đánh giá mô hình":
        page_model_evaluation(metrics)
    elif page == "Giải thích mô hình":
        page_explainability()
    elif page == "Nhãn gốc 0–4":
        page_original_labels(data)
    elif page == "Xuất báo cáo":
        page_export(data, metrics)


if __name__ == "__main__":
    main()
