# Dự báo lưu lượng giao thông I-94 trong 5 giờ

Dùng 24 giờ quan sát gần nhất để dự báo `traffic_volume` tại 5 giờ liên tiếp. Ví dụ, khi đã có số liệu đến 08:00, đầu ra là lưu lượng lúc 09:00, 10:00, 11:00, 12:00 và 13:00.

## Chạy bằng môi trường của deeplearning_final_project

Từ thư mục gốc, chạy trong CMD hoặc PowerShell:

```powershell
.\.venv\Scripts\python.exe -m task2_forecasting.predict --model-dir task2_forecasting/artifacts/hybrid --csv task2_forecasting/data/raw/Metro_Interstate_Traffic_Volume.csv
```

Để huấn luyện lại, chạy lệnh sau. Huấn luyện ghi đè mô hình và kết quả trong artifacts của task này.

```powershell
.\.venv\Scripts\python.exe -m task2_forecasting.train
```

## Dữ liệu và thiết kế thí nghiệm

CSV có 48.204 dòng, tương ứng 40.575 giờ riêng biệt. Các dòng cùng giờ có cùng lưu lượng. Pipeline giữ một giá trị cho mỗi giờ, sắp xếp tăng dần và tạo lưới giờ đầy đủ. Quy tắc cửa sổ phụ thuộc cấu hình complete, hybrid hoặc profile được mô tả bên dưới. Kết quả đánh giá sử dụng năm nhãn thực đo cho mỗi mẫu. Dữ liệu nguồn do John Hogue công bố năm 2019, theo giấy phép CC BY 4.0. [UCI Machine Learning Repository](https://doi.org/10.24432/C5X60B) · [Giấy phép dữ liệu](https://creativecommons.org/licenses/by/4.0/)

Chia 70% / 15% / 15% theo số giờ phân biệt đã sắp xếp. Cả 5 nhãn của mỗi cửa sổ phải thuộc cùng một tập. Đánh giá cuốn chiếu mỗi giờ, dùng lưu lượng thực tế đã có đến thời điểm phát hành dự báo. Trung bình và độ lệch chuẩn dùng để chuẩn hóa lưu lượng chỉ được tính trên train.

Encoder GRU đọc lưu lượng chuẩn hóa, cờ thiếu cùng sin/cos của giờ trong ngày và thứ trong tuần. Decoder GRU khởi tạo từ trạng thái cuối của encoder, nhận thông tin lịch đã biết của 5 giờ đích. Mỗi trạng thái decoder dùng dot-product Attention trên 24 trạng thái encoder để tổng hợp ngữ cảnh rồi dự báo một giá trị. Mô hình dùng lưu lượng và lịch, không cần dự báo thời tiết. Huấn luyện với Adam và MSE, seed 42, tối đa 20 epoch, chọn trọng số có validation loss thấp nhất.

Với sai số $e_i = y_i - \hat{y}_i$, tính trên thang lưu lượng gốc:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| MAE | $\sum_i \lvert e_i\rvert/n$ | Sai số tuyệt đối trung bình, xe/giờ |
| RMSE | $\sqrt{\sum_i e_i^2/n}$ | Cùng đơn vị với MAE, nhạy hơn với sai số lớn |
| R² và NSE | $1-\sum_i e_i^2/\sum_i(y_i-\bar y)^2$ | 1 là hoàn hảo, 0 ngang dự báo bằng trung bình quan sát, âm là kém hơn |

R² dùng định nghĩa điểm hồi quy ngoài mẫu nên trùng NSE khi tính trên cùng tập cặp dự báo–quan sát. Nếu toàn bộ quan sát bằng nhau thì hai chỉ số này không xác định. Với từng bước, lấy một cột của ma trận dự báo. Với kết quả gộp, trải phẳng cả 5 cột rồi tính lại từng chỉ số. Một giờ thực tế có thể được dự báo từ nhiều thời điểm và mỗi lần dự báo có cùng trọng số. [scikit-learn, Regression metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics) · [USACE, Nash–Sutcliffe Efficiency](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/calibration/calibration-summary-statistics)

## Pipeline xử lý giờ thiếu

Lệnh huấn luyện hiện chạy ba cấu hình complete, hybrid và profile. Module
preprocessing.py tạo lưới 52.551 giờ, giữ NaN cho 11.976 giờ thiếu và sử dụng
ranh giới validation 2017-05-10 05:00, test 2018-01-19 15:00.

- complete chỉ nhận cửa sổ đủ 24 giờ lịch sử.
- hybrid nhận tối đa một giờ thiếu, nội suy hai hàng liền kề ở giữa cửa sổ,
  dùng trung vị thứ–giờ từ train ở đầu hoặc cuối cửa sổ.
- profile nhận cùng các cửa sổ với hybrid và dùng trung vị thứ–giờ cho mọi vị trí thiếu.

Thống kê chuẩn hóa và hồ sơ trung vị chỉ sử dụng quan sát thật trong train.
Mọi cửa sổ huấn luyện hoặc đánh giá có đủ năm nhãn thực đo thuộc cùng một tập.
Encoder nhận sáu đặc trưng theo thứ tự volume, missing, hour_sin, weekday_sin,
hour_cos, weekday_cos. Decoder nhận bốn đặc trưng lịch với cùng thứ tự.

Chọn hybrid hoặc profile theo MAE gộp trên cùng các thời điểm validation.
complete là đối chứng trên nhóm lịch sử đầy đủ. Module evaluate.py báo chỉ số
theo từng bước và nhóm complete/interior/first/last. Coverage ghi candidates
(số thời điểm đủ phạm vi lịch sử và nhãn trong tập), predictable (đủ đầu vào
theo quy tắc), evaluable (đủ cả đầu vào và năm nhãn thật).

Mỗi cấu hình lưu model.keras, preprocessing.json, history.json và validation.json
trong artifacts/<tên cấu hình>/. artifacts/comparison.json lưu cấu hình được chọn
và kết quả test. test_predictions.npz trong thư mục cấu hình được chọn lưu
actual, predicted, target_times và groups.

Tập test đã được xem ở thí nghiệm trước. Kết quả mới là đánh giá tiếp nối trên
cùng giai đoạn, với quyết định chọn cách điền dựa trên validation.

