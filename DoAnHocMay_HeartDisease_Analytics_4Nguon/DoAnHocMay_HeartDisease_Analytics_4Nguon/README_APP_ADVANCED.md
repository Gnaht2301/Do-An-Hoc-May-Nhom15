# HEART DISEASE ANALYTICS – ỨNG DỤNG KHAI THÁC 4 NGUỒN DỮ LIỆU

## 1. Phiên bản này có gì?

Ứng dụng Streamlit mới khai thác bốn tệp dữ liệu processed có cấu trúc chung 13 thuộc tính:

- Cleveland: 303 mẫu
- Hungary: 294 mẫu
- Switzerland: 123 mẫu
- Long Beach VA: 200 mẫu
- Tổng cộng: 920 mẫu

Ứng dụng dùng 13 thuộc tính đầu vào và nhãn nhị phân `target` được tạo từ `num` (`num == 0` thành 0; `num > 0` thành 1). Trường `source` được giữ để thống kê và đánh giá theo nguồn, không đưa vào mô hình làm đặc trưng.

## 2. Các phân hệ của app.py

1. **Tổng quan:** quy mô mẫu, phân bố Target, mô hình được chọn và chỉ số Test.
2. **Khám phá dữ liệu:** lọc theo nguồn/Target, xem bản ghi, thống kê mô tả, biểu đồ thuộc tính và từ điển 13 trường.
3. **So sánh 4 nguồn:** số mẫu, tỷ lệ Target theo nguồn, trung bình chỉ số số học, bản đồ thiếu dữ liệu và Leave-One-Source-Out.
4. **Chất lượng dữ liệu:** thiếu theo thuộc tính/nguồn, kiểm tra giá trị 0 được xem là dấu hiệu chưa đo, bản ghi trùng để rà soát và mô tả Pipeline.
5. **Dự đoán một mẫu:** nhập 13 thuộc tính, chọn một trong năm mô hình đã huấn luyện, xem nhãn và điểm mô hình.
6. **Dự đoán hàng loạt:** tải CSV/Excel, kiểm tra 13 cột, dự đoán, tải kết quả CSV/Excel.
7. **Đánh giá mô hình:** so sánh năm mô hình qua 5-fold CV, Confusion Matrix, ROC, kết quả Test theo nguồn và Leave-One-Source-Out.
8. **Giải thích mô hình:** Permutation Importance toàn cục trên tập Test.
9. **Nhãn gốc 0–4:** xem các mức `num` còn tồn tại theo nguồn và kết quả thử nghiệm đa lớp riêng.
10. **Xuất báo cáo:** tải Excel nhiều sheet và CSV dữ liệu đã làm sạch.

## 3. Kiểm tra dữ liệu và quy tắc làm sạch

Trong các tệp processed, dấu `?` được đọc thành giá trị thiếu. Quá trình kiểm tra thêm phát hiện:

- `chol = 0` có ở toàn bộ 123 dòng Switzerland và 49 dòng Long Beach VA.
- `trestbps = 0` xuất hiện một lần ở Long Beach VA.

Ứng dụng/huấn luyện xem những giá trị 0 nêu trên là sentinel chưa có phép đo và chuyển thành thiếu. Sau quy tắc này, có 1.932 ô thiếu trên 920 × 13 thuộc tính (xấp xỉ 16,15%). `ca`, `thal` và `slope` là các trường có tỷ lệ thiếu cao. Việc điền giá trị không khôi phục phép đo gốc.

Pipeline của mô hình chính:

- Biến số liên tục: median imputation + missing indicator + StandardScaler.
- Biến phân loại/mã nhóm: most-frequent imputation + missing indicator + OneHotEncoder.
- `source` và `num` không được đưa vào X.

Có 4 dòng nằm trong nhóm bản ghi trùng khớp hoàn toàn theo nguồn, 13 trường và nhãn gốc. Chúng được giữ vì bộ dữ liệu không có mã bệnh nhân để xác minh có phải cùng người hay không; khi chia dữ liệu, nhóm bản ghi trùng được gom để tránh lọt sang hai phía Train/Test.

## 4. Kết quả mô hình nhị phân

Chạy `train_full_data.py` trên cấu hình đóng gói hiện tại cho kết quả:

- Train: 735 mẫu; Test: 185 mẫu.
- Random Forest đứng đầu theo CV Accuracy trung bình: 83,81% (độ lệch chuẩn 3,40%).
- Test Accuracy: 81,62%.
- Test Precision lớp 1: 85,57%.
- Test Recall lớp 1: 80,58%.
- Test F1 lớp 1: 83,00%.
- Test ROC-AUC: 89,52%.
- Confusion Matrix: TN=68, FP=14, FN=20, TP=83.

Đây là kết quả thực nghiệm trên bộ dữ liệu lịch sử này, không phải xác nhận lâm sàng. Phép kiểm tra Leave-One-Source-Out có kết quả khác nhau giữa các cơ sở, cho thấy không nên suy rộng hiệu năng từ phép chia ngẫu nhiên sang một bệnh viện mới.

## 5. Thử nghiệm nhãn gốc 0–4

Tệp `processed.hungarian.data` hiện chứa nhãn `num` chỉ gồm 0/1. Vì vậy không thể thực hiện bài toán 5 lớp bằng đủ cả bốn tệp processed hiện tại mà không tự tạo nhãn không có căn cứ.

`train_multiclass_experiment.py` là thử nghiệm riêng trên Cleveland, Switzerland và Long Beach VA (626 mẫu), nơi các mức 0–4 còn được ghi nhận. Kết quả test được lưu ở `outputs_multiclass_experiment/`. Với kết quả thử nghiệm hiện tại, Accuracy 46,03%, Macro F1 35,66%; nhãn 4 chỉ có 28 mẫu trong toàn bộ tập và 6 mẫu ở Test. Đây chỉ là nghiên cứu khám phá nhãn gốc, không gọi là bốn giai đoạn lâm sàng và không thay thế mô hình nhị phân chính.

## 6. Cài đặt và chạy trên Windows PowerShell

1. Giải nén ZIP.
2. Mở PowerShell tại thư mục có `app.py`.
3. Chạy:

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_full_data.txt
python train_full_data.py
python train_multiclass_experiment.py
streamlit run app.py
```

Nếu chỉ cần chạy ứng dụng chính, bước `python train_multiclass_experiment.py` là tùy chọn. Nên chạy lại hai script huấn luyện sau khi cài thư viện trên máy để tạo model tương thích với phiên bản scikit-learn tại máy.

Mở địa chỉ `http://localhost:8501` nếu Streamlit không tự mở trình duyệt.

## 7. Tệp chính

- `app.py`: ứng dụng Streamlit 10 phân hệ.
- `train_full_data.py`: đọc 4 nguồn, kiểm tra dữ liệu, huấn luyện 5 mô hình, đánh giá, lưu model zoo và báo cáo.
- `train_multiclass_experiment.py`: thử nghiệm riêng nhãn gốc 0–4 trên 3 nguồn phù hợp.
- `heart+disease/processed.*.data`: bốn tệp dữ liệu đầu vào.
- `heart_model.pkl`: mô hình tốt nhất cho phân loại nhị phân.
- `models_all.pkl`: năm pipeline đã huấn luyện để chọn mô hình trong app.
- `heart_model_multiclass_experiment.pkl`: mô hình thử nghiệm 0–4, tách khỏi mô hình chính.
- `outputs_full_data/`: audit, mô hình, kết quả Test, biểu đồ và dự đoán.
- `outputs_multiclass_experiment/`: kết quả thử nghiệm nhãn gốc 0–4.

## 8. Giới hạn phải nêu trong báo cáo

- Đây là dữ liệu 920 mẫu từ bốn nguồn, không đại diện cho mọi quần thể.
- Thiếu dữ liệu đáng kể ở `ca`, `thal`, `slope`; điền thiếu không phục hồi giá trị thật.
- Tỷ lệ nhãn khác nhau giữa các nguồn.
- Nhãn `num` đã được chuyển thành hai lớp trong mô hình chính; mất thông tin phân biệt mức 1–4.
- Hungary processed chỉ còn nhãn 0/1; thử nghiệm 0–4 không thể dùng nguồn Hungary.
- Điểm `predict_proba` là đầu ra mô hình, chưa được hiệu chỉnh và xác nhận như xác suất lâm sàng.
- Ứng dụng là sản phẩm học tập, không phải thiết bị y tế, không chẩn đoán và không đề xuất điều trị.
