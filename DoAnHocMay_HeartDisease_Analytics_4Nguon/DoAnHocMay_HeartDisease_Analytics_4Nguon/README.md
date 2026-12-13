# HEART DISEASE ANALYTICS – PHIÊN BẢN ỨNG DỤNG ĐA NGUỒN

Đây là phiên bản ứng dụng mới, mở rộng từ bản chỉ dùng Cleveland sang cả bốn nguồn dữ liệu processed: Cleveland, Hungary, Switzerland và Long Beach VA.

## Chạy nhanh trên Windows

Mở PowerShell tại thư mục vừa giải nén và chạy:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_APP.ps1
```

Script sẽ tạo môi trường ảo, cài thư viện, huấn luyện mô hình nhị phân 4 nguồn, chạy thử nghiệm nhãn gốc 0–4 trên 3 nguồn phù hợp rồi mở Streamlit. Nếu không muốn huấn luyện thử nghiệm nhiều lớp, có thể cài thư viện và chạy `streamlit run app.py` sau khi đã có các tệp mô hình.

## Ứng dụng có 10 phân hệ

1. Tổng quan dữ liệu và chỉ số mô hình.
2. Khám phá dữ liệu, lọc bản ghi và từ điển 13 thuộc tính.
3. So sánh bốn nguồn.
4. Kiểm tra chất lượng, dữ liệu thiếu, giá trị sentinel và dòng trùng.
5. Dự đoán một mẫu bằng một trong năm thuật toán.
6. Dự đoán hàng loạt CSV/Excel.
7. Đánh giá mô hình: Cross-validation, Confusion Matrix, ROC, kết quả theo nguồn và Leave-One-Source-Out.
8. Giải thích toàn cục bằng Permutation Importance.
9. Phân tích nhãn `num` gốc 0–4 và kết quả thử nghiệm riêng.
10. Xuất Excel tổng hợp và CSV dữ liệu đã làm sạch.

## Phạm vi dữ liệu

- Cleveland: 303 mẫu.
- Hungary: 294 mẫu.
- Switzerland: 123 mẫu.
- Long Beach VA: 200 mẫu.
- Tổng: 920 mẫu, 13 thuộc tính đầu vào và nhãn gốc `num`.

Ứng dụng chính chuyển `num == 0` thành Target 0 và `num > 0` thành Target 1. Cột `source` dùng cho kiểm toán và chia nhóm, không đưa vào mô hình dự đoán.

**Lưu ý nhãn nhiều lớp:** tệp processed Hungary chỉ còn nhãn 0/1, vì vậy thử nghiệm nhãn 0–4 được tách riêng trên Cleveland, Switzerland và Long Beach VA. Không diễn giải nhãn num 1–4 thành các giai đoạn lâm sàng.

## Kết quả mô hình nhị phân hiện có

- Train 735 mẫu, Test 185 mẫu.
- Random Forest: CV Accuracy trung bình 83,81%.
- Test Accuracy 81,62%; Precision lớp 1 85,57%; Recall lớp 1 80,58%; F1 lớp 1 83,00%; ROC-AUC 89,52%.

Chạy lại `python train_full_data.py` để tạo lại kết quả trên phiên bản thư viện cài tại máy.

## Tài liệu

Xem `README_APP_ADVANCED.md` để biết cách xử lý thiếu dữ liệu, tiền xử lý, đánh giá mô hình, giới hạn và cách sử dụng từng phân hệ.

## Cảnh báo

Ứng dụng là sản phẩm học tập minh họa học máy. Điểm xác suất là đầu ra của mô hình, chưa phải xác suất lâm sàng đã được hiệu chỉnh và xác nhận. Không sử dụng ứng dụng để tự chẩn đoán hoặc quyết định điều trị.
