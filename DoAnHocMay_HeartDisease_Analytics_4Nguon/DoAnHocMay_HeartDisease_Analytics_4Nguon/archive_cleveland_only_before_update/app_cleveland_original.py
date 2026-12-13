import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Chẩn đoán bệnh tim", page_icon="❤️")

@st.cache_resource
def load_model():
    return joblib.load("heart_model.pkl")

model = load_model()

st.title("❤️ Ứng dụng chẩn đoán bệnh tim")
st.caption("Đồ án môn Học máy. Kết quả chỉ mang tính minh họa, không thay thế chẩn đoán y khoa.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Tuổi", 20, 100, 55)
    sex = st.selectbox("Giới tính", [1, 0], format_func=lambda x: "Nam" if x == 1 else "Nữ")
    cp = st.selectbox("Loại đau ngực (cp)", [1, 2, 3, 4],
                      format_func=lambda x: {1: "1 - Đau thắt ngực điển hình",
                                             2: "2 - Đau thắt ngực không điển hình",
                                             3: "3 - Đau không do tim",
                                             4: "4 - Không triệu chứng"}[x])
    trestbps = st.number_input("Huyết áp lúc nghỉ (mm Hg)", 80, 220, 130)
    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, 240)
    fbs = st.selectbox("Đường huyết lúc đói > 120 mg/dl", [0, 1],
                       format_func=lambda x: "Có" if x == 1 else "Không")
    restecg = st.selectbox("Điện tâm đồ lúc nghỉ (restecg)", [0, 1, 2])

with col2:
    thalach = st.number_input("Nhịp tim tối đa đạt được", 60, 220, 150)
    exang = st.selectbox("Đau thắt ngực khi gắng sức", [0, 1],
                         format_func=lambda x: "Có" if x == 1 else "Không")
    oldpeak = st.number_input("oldpeak (ST chênh xuống)", 0.0, 7.0, 1.0, step=0.1)
    slope = st.selectbox("Độ dốc đoạn ST (slope)", [1, 2, 3])
    ca = st.selectbox("Số mạch máu chính tô màu (ca)", [0, 1, 2, 3])
    thal = st.selectbox("Thalassemia (thal)", [3, 6, 7],
                        format_func=lambda x: {3: "3 - Bình thường",
                                               6: "6 - Khiếm khuyết cố định",
                                               7: "7 - Khiếm khuyết có hồi phục"}[x])

if st.button("Dự đoán", type="primary"):
    x = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg,
                       thalach, exang, oldpeak, slope, ca, thal]],
                     columns=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                              "thalach", "exang", "oldpeak", "slope", "ca", "thal"])
    pred = model.predict(x)[0]
    prob = model.predict_proba(x)[0][1]

    if pred == 1:
        st.error(f"⚠️ Có nguy cơ mắc bệnh tim (xác suất {prob:.1%})")
    else:
        st.success(f"✅ Nguy cơ thấp (xác suất bệnh {prob:.1%})")
    st.progress(float(prob))