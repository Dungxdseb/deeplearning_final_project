# Task 2 — Dự báo lưu lượng giao thông I-94

Dùng 12 hoặc 24 giờ lịch sử để dự báo traffic_volume trong 5 giờ liên tiếp.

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
       → validation chọn cấu hình → train phiên bản bỏ attention
       → evaluate.py dùng metrics.py đánh giá test → artifacts/
```

predict.py dùng cùng logic xử lý đặc trưng và thống kê đã lưu để dự báo dữ liệu mới.

## Tạo bảng processed

CSV gốc có 48.204 dòng, tương ứng 40.575 giờ quan sát. Lưới đầy đủ có 52.551 giờ, gồm 11.976 giờ thiếu lưu lượng.

| Cột | Cách xử lý |
|---|---|
| date_time | Chấp nhận ISO hoặc tháng/ngày/năm (có hoặc không có giây), kiểm tra đúng giờ, gom thời điểm trùng, dựng lưới mỗi giờ một dòng. |
| traffic_volume | Kiểm tra số nguyên không âm. Giá trị cùng giờ phải thống nhất, nếu mâu thuẫn thì báo lỗi. Giờ thiếu giữ NaN. |
| temp | Đánh dấu giá trị ≤ 0 K là thiếu, lấy trung vị hợp lệ cùng giờ. |
| rain_1h | Đánh dấu giá trị âm và 9831.3 là thiếu, lấy trung vị cùng giờ. Giữ giá trị 0. |
| snow_1h | Đánh dấu giá trị âm là thiếu, lấy trung vị cùng giờ. Giữ giá trị 0. |
| clouds_all | Giữ khoảng 0–100%, lấy trung vị hợp lệ cùng giờ. |
| weather_main | Multi-hot theo giờ. Rain và Drizzle cùng xuất hiện thì bật cả hai cột. |
| weather_main_missing | Bằng 1 khi toàn bộ cột loại thời tiết của giờ đó bằng 0. |
| holiday | Tạo is_holiday. Ngày có nhãn lễ được gán 1 cho mọi giờ trong ngày. |
| weather_description | Loại khỏi bảng. |

Bảng processed giữ các số đo còn thiếu. Điền thiếu và chuẩn hóa được áp dụng khi tạo đầu vào model.

## Chia tập và tạo cửa sổ

| Tập | Thời gian của nhãn |
|---|---|
| Train | Trước 2017-05-10 05:00 |
| Validation | Từ 2017-05-10 05:00 đến trước 2018-01-19 15:00 |
| Test | Từ 2018-01-19 15:00 đến cuối dữ liệu |

Cửa sổ trượt mỗi lần một giờ, gồm 12/24 giờ lịch sử và 5 giờ nhãn. Cả 5 nhãn phải thuộc cùng một tập. Lịch sử có thể bắt đầu ở cuối tập trước. Thiếu bất kỳ nhãn lưu lượng nào sẽ loại cả cửa sổ khỏi train hoặc đánh giá.

| Phương pháp | Xử lý lưu lượng thiếu trong lịch sử |
|---|---|
| complete | Chỉ giữ cửa sổ có đủ số đo. |
| hybrid | Cho phép thiếu tối đa 1 giờ. Ở giữa lấy trung bình hai giờ kề trong lịch sử, ở biên dùng trung vị thứ–giờ từ train. |
| profile | Cho phép thiếu tối đa 1 giờ, điền bằng trung vị thứ–giờ từ train. |

Nếu nhóm thứ–giờ không có số đo train, trung vị profile lấy từ nhóm ngày thường/cuối tuần cùng giờ; nếu vẫn rỗng thì dùng trung vị lưu lượng toàn train.

Lưu lượng được chuẩn hóa bằng trung bình và độ lệch chuẩn của số đo thật trong train. Bốn biến thời tiết số được điền bằng trung vị train rồi chuẩn hóa bằng trung bình và độ lệch chuẩn train. Giữ cờ thiếu cho từng biến. Thống kê được lưu để dùng lại ở validation, test và dự báo.

Tên loại thời tiết hiện được xác định từ toàn bộ bảng processed. Nhãn lễ được lan theo ngày từ CSV. Khi triển khai, cần cung cấp lịch lễ đã biết tại thời điểm dự báo.

## Đầu vào và model

| Đầu vào | Đặc trưng | Kích thước mỗi mẫu |
|---|---|---|
| Encoder | Lưu lượng, cờ thiếu lưu lượng, 4 sin/cos giờ và thứ, is_holiday, 4 biến thời tiết số, 4 cờ thiếu tương ứng, 11 loại thời tiết, weather_main_missing | 12 × 27 hoặc 24 × 27 |
| Decoder | hour_sin, weekday_sin, hour_cos, weekday_cos, is_holiday | 5 × 5 |
| Nhãn | 5 lưu lượng thực đo, chuẩn hóa khi train | 5 |

```text
Lịch sử → Encoder GRU(24) → toàn bộ trạng thái → Attention
                       → trạng thái cuối → Decoder GRU(24)
Lịch tương lai ───────────────────────────→ Decoder
Decoder + context → Concatenate → Dense(1) → Reshape(5)
```

Attention dùng trạng thái decoder làm query, trạng thái encoder làm key/value và hệ số scale học được. Phiên bản bỏ attention đưa chuỗi decoder trực tiếp qua Dense(1). Đầu ra được đổi về xe/giờ rồi chặn dưới tại 0 bằng `maximum(prediction, 0)` trước khi chấm điểm validation/test hoặc xuất dự báo. Loss khi train vẫn là MSE trên thang chuẩn hóa, không áp dụng bước chặn này.

## Huấn luyện và chọn cấu hình

1. Train 6 cấu hình có attention, kết hợp 12/24 giờ với complete/hybrid/profile.
2. Lấy giao các thời điểm bắt đầu dự báo hợp lệ của cả 6 cấu hình, tính `selection_MAE` trên cùng các cửa sổ validation này và chọn giá trị thấp nhất. Khi bằng MAE, ưu tiên cấu hình có nhiều cửa sổ validation hợp lệ hơn. Test không được dùng để chọn cấu hình.
3. Train lại cấu hình được chọn với attention tắt.
4. Đánh giá hai phiên bản trên cùng cửa sổ test.

Tổng cộng 7 lượt. Mỗi lượt đặt lại seed 42, dùng Adam, MSE, batch size 256, tối đa 20 epoch. Early stopping theo val_loss với patience 3 và khôi phục trọng số tốt nhất.

MAE tổng thể (`overall.MAE`) vẫn tính trên toàn bộ cửa sổ hợp lệ riêng của từng cấu hình để báo cáo hiệu năng và độ bao phủ. Chỉ `selection_MAE` trên giao chung được dùng để chọn cấu hình; `selection_windows` ghi số cửa sổ chung. Báo cáo bổ sung `paired_lookback_MAE` trên giao thời điểm validation giữa 12h và 24h của từng phương pháp, cùng `missing_history` cho nhóm có lưu lượng lịch sử thiếu. Phiên bản không attention chỉ dùng để so sánh sau khi chọn, không tham gia vòng chọn 6 cấu hình.

## Kết quả và artifacts

```text
artifacts/
├── 12h_complete_attention/
├── 12h_hybrid_attention/
├── 12h_profile_attention/
├── 24h_complete_attention/
├── 24h_hybrid_attention/
├── 24h_profile_attention/
├── <cấu hình được chọn>_no_attention/
└── comparison.json
```

| File | Nội dung |
|---|---|
| comparison.json | Tổng hợp validation, cấu hình được chọn, quy tắc chọn, kết quả và coverage test. |
| model.keras | Model và trọng số đã học của từng cấu hình. |
| preprocessing.json | Thống kê train, thứ tự cột, lookback, phương pháp điền và cờ attention. |
| history.json | loss và val_loss từng epoch. |
| loss.png | Biểu đồ train/validation loss riêng của từng cấu hình. |
| loss_comparison.png | Biểu đồ tổng hợp cả 7 cấu hình tại gốc artifacts; mỗi cấu hình một màu, train nét liền, validation nét đứt. Tự tạo sau khi train xong cấu hình không attention. Loss là MSE trên thang chuẩn hóa, không phải MAE xe/giờ. |
| validation.json | Chỉ số validation của từng cấu hình. |
| test.json | Chỉ số test của hai phiên bản được so sánh cuối. |
| test_predictions.npz | actual, predicted, target_times và groups để phân tích hoặc vẽ biểu đồ. |

Khi bắt đầu, train xóa các thư mục cấu hình được quản lý (12h/24h × complete/hybrid/profile × attention/no_attention) và `comparison.json` cũ, rồi tạo kết quả mới. Sao lưu artifacts trước nếu cần giữ lần chạy trước. Chạy module evaluate chỉ đọc `comparison.json` để in bảng, không chạy lại suy luận; việc tính và lưu chỉ số do train gọi hàm `evaluate()` thực hiện. MAE và RMSE có đơn vị xe/giờ; R² và NSE không có đơn vị. Các chỉ số được tính sau khi đổi dự báo về thang lưu lượng gốc, theo tổng thể, từng giờ dự báo và nhóm complete/interior/first/last. R² và NSE dùng cùng công thức nên trùng nhau, giá trị không xác định khi nhãn có phương sai bằng 0. Chỉ số gộp trải phẳng cả 5 giờ, mỗi cặp dự báo–quan sát có cùng trọng số.

Coverage gồm candidates (số cửa sổ được xét), predictable (đủ đầu vào), evaluable (đủ đầu vào và 5 nhãn thật). Tập test đã được xem trong các thí nghiệm trước, kết quả mới là đánh giá tiếp nối trên cùng giai đoạn.

## Kết quả hiện tại (seed 42)

Số liệu lấy từ `artifacts/comparison.json` của lần train đầy đủ gần nhất, không phải trung bình nhiều seed. Việc tối giản code sau đó đã được kiểm tra đầu ra dữ liệu tương đương và chạy thử train/predict; chưa train lại toàn bộ sau lần tối giản.

MAE/RMSE có đơn vị xe/giờ. MAE chọn cấu hình được tính trên 5.747 cửa sổ chung; MAE/RMSE tổng thể dùng số cửa sổ riêng ghi trong bảng.

| Cấu hình | Cửa sổ validation | MAE | RMSE | MAE chọn cấu hình |
|---|---:|---:|---:|---:|
| 12h_complete_attention | 5886 | 263.224 | 388.448 | 262.835 |
| 12h_hybrid_attention | 5990 | 254.458 | 377.953 | 254.318 |
| 12h_profile_attention | 5990 | 254.781 | 378.306 | 254.614 |
| 24h_complete_attention | 5747 | 245.564 | 371.561 | 245.564 |
| 24h_hybrid_attention | 5942 | 240.940 | 367.593 | 242.093 |
| 24h_profile_attention | 5942 | 240.878 | 367.456 | 242.040 |
| 24h_profile_no_attention | 5942 | 246.339 | 369.779 | — |

Cấu hình được chọn: **24h_profile_attention**. Profile chỉ hơn hybrid khoảng 0,054 xe/giờ trên giao validation, nên không kết luận profile vượt trội rõ rệt từ một seed.

| Cấu hình test | Cửa sổ | MAE | RMSE | R² = NSE |
|---|---:|---:|---:|---:|
| 24h_profile_attention | 5993 | 223.037 | 334.646 | 0.971 |
| 24h_profile_no_attention | 5993 | 225.883 | 331.348 | 0.972 |

Hai phiên bản dùng cùng 5.993 cửa sổ test (98,2% trong 6.101 cửa sổ được xét), tương ứng 29.965 cặp dự báo–nhãn. Attention có MAE thấp hơn, còn phiên bản không attention có RMSE thấp hơn.

## Dự báo

Ví dụ với model đã lưu, chạy từ thư mục gốc.

```powershell
python -m task2_forecasting.predict --model-dir task2_forecasting/artifacts/24h_profile_attention --csv task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv
```

predict lấy 12/24 giờ cuối theo model, xử lý đặc trưng bằng thống kê đã lưu, rồi in JSON gồm 5 giờ ngay sau mốc cuối CSV và lưu lượng dự báo. Lịch sử thiếu lưu lượng vượt ngưỡng sẽ gây lỗi.

Thêm --holiday-date YYYY-MM-DD để cung cấp ngày lễ tương lai đã biết, có thể lặp cho nhiều ngày. Các ngày chưa có nhãn trong CSV hoặc tùy chọn này được xem là ngày thường.

## Nguồn dữ liệu

Dữ liệu Metro Interstate Traffic Volume do John Hogue công bố năm 2019, theo giấy phép CC BY 4.0.

[UCI Machine Learning Repository](https://doi.org/10.24432/C5X60B) · [Giấy phép CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
