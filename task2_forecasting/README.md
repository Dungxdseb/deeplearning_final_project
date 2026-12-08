# Task 2 — Dự báo lưu lượng giao thông I-94

Dùng 24 giờ lịch sử để dự báo traffic_volume trong 5 giờ liên tiếp.

## Chạy chương trình

Chạy từ thư mục gốc dự án. Chuẩn bị CSV tại task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv.

```powershell
uv sync --locked
.\.venv\Scripts\Activate.ps1
python -m task2_forecasting.preprocessing
python -m task2_forecasting.train
python -m task2_forecasting.evaluate
```

preprocessing tạo data/processed/traffic_hourly.csv. Train tự tạo bảng nếu chưa tồn tại. Khi CSV gốc thay đổi, chạy lại preprocessing. Folder data được lưu cục bộ, teammate cần chuẩn bị CSV gốc.

## Pipeline và các file

```text
CSV gốc → preprocessing.py → bảng processed theo giờ
       → thống kê train và tạo cửa sổ → train.py gọi model.py
       → train hai phiên bản có và không có attention
       → evaluate.py dùng metrics.py đánh giá test → artifacts/
```

predict.py dùng cùng logic xử lý đặc trưng và thống kê đã lưu để dự báo dữ liệu mới.

## Tạo bảng processed

CSV gốc có 48.204 dòng, tương ứng 40.575 giờ quan sát. Lưới đầy đủ có 52.551 giờ, gồm 11.976 giờ thiếu lưu lượng.

| Cột | Cách xử lý |
|---|---|
| date_time | Chấp nhận ISO hoặc tháng/ngày/năm (có hoặc không có giây), gom thời điểm trùng, dựng lưới mỗi giờ một dòng. |
| traffic_volume | Chuyển sang số, lấy giá trị không thiếu đầu tiên trong cùng giờ. Giờ thiếu giữ NaN. |
| temp | Đánh dấu giá trị ≤ 0 K là thiếu, lấy trung vị hợp lệ cùng giờ. |
| rain_1h | Đánh dấu giá trị âm và 9831.3 là thiếu, lấy trung vị cùng giờ. Giữ giá trị 0. |
| snow_1h | Đánh dấu giá trị âm là thiếu, lấy trung vị cùng giờ. Giữ giá trị 0. |
| clouds_all | Giữ khoảng 0–100%, lấy trung vị hợp lệ cùng giờ. |
| weather_main | Gom các nhãn cùng giờ, giữ chuỗi nhãn trong processed. Sau khi chia tập, mã hóa multi-hot theo danh sách loại chỉ lấy từ train. |
| weather_main_missing | Tạo sau khi chia tập; bằng 1 khi không có loại thời tiết nào trong danh sách train được ghi nhận. Giờ chỉ có loại chưa thấy cũng nhận cờ 1. |
| holiday | Giữ nhãn trong processed; sau khi chia tập tạo is_holiday và lan theo ngày riêng trong từng tập. |
| weather_description | Loại khỏi bảng. |

Bảng processed giữ các số đo còn thiếu. Điền thiếu và chuẩn hóa được áp dụng khi tạo đầu vào model.

## Chia tập và tạo cửa sổ

| Tập | Thời gian của nhãn |
|---|---|
| Train | Trước 2017-05-10 05:00 |
| Validation | Từ 2017-05-10 05:00 đến trước 2018-01-19 15:00 |
| Test | Từ 2018-01-19 15:00 đến cuối dữ liệu |

Cửa sổ trượt mỗi lần một giờ, gồm 24 giờ lịch sử và 5 giờ nhãn. Cả 5 nhãn phải thuộc cùng một tập. Lịch sử có thể bắt đầu ở cuối tập trước. Thiếu bất kỳ nhãn lưu lượng nào sẽ loại cả cửa sổ khỏi train hoặc đánh giá.

| Phương pháp | Xử lý lưu lượng thiếu trong lịch sử |
|---|---|
| profile | Cho phép thiếu tối đa 1 giờ, điền bằng trung vị thứ–giờ từ train. |

Nếu nhóm thứ–giờ không có số đo train, trung vị profile lấy từ nhóm ngày thường/cuối tuần cùng giờ; nếu vẫn rỗng thì dùng trung vị lưu lượng toàn train.

Lưu lượng được chuẩn hóa bằng trung bình và độ lệch chuẩn của số đo thật trong train. Bốn biến thời tiết số được điền bằng trung vị train rồi chuẩn hóa bằng trung bình và độ lệch chuẩn train. Giữ cờ thiếu cho từng biến. Thống kê được lưu để dùng lại ở validation, test và dự báo.

Danh sách loại thời tiết được xác định chỉ từ train và lưu trong preprocessing.json. Validation/test/predict dùng đúng danh sách này, không tạo cột mới cho loại chưa thấy; nếu giờ đó chỉ có loại chưa thấy thì weather_main_missing = 1. Holiday dùng một cờ nhị phân cố định, không học danh sách ngày lễ; nhãn được lan theo ngày riêng trong mỗi tập. Khi triển khai, cần cung cấp lịch lễ đã biết tại thời điểm dự báo. Nếu processed thuộc phiên bản cũ, chạy lại module preprocessing để tạo bảng mới.

## Đầu vào và model

| Đầu vào | Đặc trưng | Kích thước mỗi mẫu |
|---|---|---|
| Encoder | Lưu lượng, cờ thiếu lưu lượng, 4 sin/cos giờ và thứ, is_holiday, 4 biến thời tiết số, 4 cờ thiếu tương ứng, 11 loại thời tiết, weather_main_missing | 24 × 27 |
| Decoder | hour_sin, weekday_sin, hour_cos, weekday_cos, is_holiday | 5 × 5 |
| Nhãn | 5 lưu lượng thực đo, chuẩn hóa khi train | 5 |

```text
Lịch sử → Encoder GRU(24) → toàn bộ trạng thái → Attention
                       → trạng thái cuối → Decoder GRU(24)
Lịch tương lai ───────────────────────────→ Decoder
Decoder + context → Concatenate → Dense(1) → Reshape(5)
```

Attention dùng trạng thái decoder làm query, trạng thái encoder làm key/value và hệ số scale học được. Phiên bản bỏ attention đưa chuỗi decoder trực tiếp qua Dense(1). Đầu ra được đổi về xe/giờ rồi chặn dưới tại 0 bằng `maximum(prediction, 0)` trước khi chấm điểm validation/test hoặc xuất dự báo. Loss khi train vẫn là MSE trên thang chuẩn hóa, không áp dụng bước chặn này.

## Huấn luyện và đánh giá

Chỉ train hai cấu hình `24h_profile_attention` và `24h_profile_no_attention` trên cùng các cửa sổ train, validation và test. Không còn vòng lựa chọn giữa các độ dài lịch sử hoặc cách điền thiếu.

Mỗi lượt đặt lại seed 42, dùng Adam, loss MSE, batch size 256 và tối đa 20 epoch. Early stopping theo val_loss với patience 3, khôi phục trọng số tốt nhất. Train không in tiến trình; không lưu history hay biểu đồ loss.

Sau khi train từng model, chương trình tính MAE, RMSE, R² và NSE trên validation và test, theo tổng thể và từng giờ dự báo. MAE và RMSE có đơn vị xe/giờ; R² và NSE không có đơn vị và dùng cùng công thức.

## Kết quả và artifacts

```text
artifacts/
└── comparison.json
saved_models/
├── 24h_profile_attention/
│   ├── model.keras
│   └── preprocessing.json
└── 24h_profile_no_attention/
    ├── model.keras
    └── preprocessing.json
```

Artifacts chỉ có một file kết quả chung gồm metrics validation/test và số cửa sổ của hai phiên bản. Không lưu biểu đồ, history, kết quả riêng từng model hay mảng dự đoán. Hai model và thống kê train nằm ở saved_models để dùng cho predict; thư mục này không được push lên Git.

Train ghi đè các file tương ứng. Không có logging, debug hay hàm xử lý lỗi riêng; lỗi thư viện được Python trả trực tiếp.

Chạy `python -m task2_forecasting.evaluate` để in bảng từ kết quả đã lưu. Lệnh này không train hoặc suy luận lại. Cần chạy train để cập nhật kết quả theo pipeline hiện tại.

Coverage gồm candidates (số cửa sổ được xét), predictable (đủ đầu vào), evaluable (đủ đầu vào và 5 nhãn thật). Với dữ liệu hiện tại, profile 24h có 19.541 cửa sổ train, 5.942 validation và 5.993 test. Tập test đã được xem trong các thí nghiệm trước; kết quả mới là đánh giá tiếp nối trên cùng giai đoạn.

## Dự báo

Ví dụ với model đã lưu, chạy từ thư mục gốc.

```powershell
python -m task2_forecasting.predict --model-dir task2_forecasting/saved_models/24h_profile_attention --csv task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv
```

predict lấy 24 giờ cuối theo model, xử lý đặc trưng bằng thống kê đã lưu, rồi in JSON gồm 5 giờ ngay sau mốc cuối CSV và lưu lượng dự báo. Các giá trị lưu lượng thiếu được điền bằng profile đã lưu. Predict không kiểm tra giới hạn một giờ thiếu như bước lọc cửa sổ train/test.

Thêm --holiday-date YYYY-MM-DD để cung cấp ngày lễ tương lai đã biết, có thể lặp cho nhiều ngày. Các ngày chưa có nhãn trong CSV hoặc tùy chọn này được xem là ngày thường.

## Nguồn dữ liệu

Dữ liệu Metro Interstate Traffic Volume do John Hogue công bố năm 2019, theo giấy phép CC BY 4.0.

[UCI Machine Learning Repository](https://doi.org/10.24432/C5X60B) · [Giấy phép CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
