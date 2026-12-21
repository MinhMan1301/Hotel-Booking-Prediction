Ghi chép từng bước (để dựng README cuối cùng)
Man làm từng bước và gửi lại những gì đã làm; Claude tóm tắt vào đây. Khi dự án xong, README sẽ được dựng từ các mục này.

Bước 1: Chia dữ liệu (đã có trong repo)
Dữ liệu: Kaggle mojtaba142/hotel-booking, lưu ở data/raw/hotel_booking.csv (khoảng 119 nghìn dòng, 36 cột).
src/data.py chia 80/20 có phân tầng theo is_canceled (random_state=42), ghi ra data/processed/train.csv và test.csv. Chạy bằng app/main.py.
Bước 2: Khám phá dữ liệu (đã có trong repo)
notebooks/explore.ipynb: thống kê mô tả, giá trị thiếu, phân bố nhãn (khoảng 37% hủy), ngoại lai (IQR và z-score), tương quan, cột định danh và cột rò rỉ.
Kết luận: bỏ company (94,3% thiếu); bỏ name, email, phone-number (định danh); bỏ reservation_status, reservation_status_date (rò rỉ nhãn).
Bước 3: Tiền xử lý (features)
src/features.py chỉ chứa hàm: prepare (agent thành chuỗi, trống thì "none"; country trống thì "unknown"; children trống thì 0), build_preprocessor (ColumnTransformer: cột số dùng median + StandardScaler; cột phân loại dùng OneHotEncoder với min_frequency=50 để gom nhóm hiếm và handle_unknown), fit_and_save, transform_and_save.
app/main.py gọi lần lượt: chia dữ liệu, fit preprocessor CHỈ trên train và lưu vào models/preprocessor.joblib, transform train/test thành data/processed/*_features.csv (182 feature + is_canceled).