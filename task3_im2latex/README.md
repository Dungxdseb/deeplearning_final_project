# Nhận dạng công thức toán thành mã LaTeX (im2latex-100k)

Đầu vào là ảnh một công thức toán, đầu ra là chuỗi token LaTeX tương ứng. Ví dụ ảnh của $x^I(\sigma + 2\pi, \tau)$ cho ra `x ^ { I } ( \sigma + 2 \pi , \tau )`. So sánh hai mô hình: DenseNet + LSTM (Model 1) và DenseNet + LSTM + attention (Model 2). Phần mở rộng: bản thay LSTM bằng GRU của cả hai mô hình, và sinh chuỗi bằng beam search thay cho greedy.

## Cách chạy

Chạy từ thư mục gốc. Tải dataset vào `data/im2latex-100k/` (chỉ cần 1 lần):

```powershell
uv run python -m task3_im2latex.get_latex_dataset
```

**EDA**: `uv run python -m task3_im2latex.eda` in thống kê dữ liệu và lưu hình `eda_*.png` vào `artifacts/figures/`.

**Train** trên Kaggle (cần GPU): tạo notebook, bật GPU và Internet, dán toàn bộ `train.py` vào một ô rồi chọn *Save Version → Save & Run All (Commit)*. Trên GPU T4, mỗi epoch khoảng 11 phút, cả lượt chạy khoảng 7 giờ. Tải thư mục `artifacts/` trong tab Output về `task3_im2latex/artifacts/`. Thư mục này không có trên GitHub (đã gitignore), lấy từ nhóm. Mỗi lượt chạy train 2 mô hình (có và không attention) với cùng loại RNN, chọn bằng `CELL` ở đầu file: hiện là `"gru"` (file kết quả có tiền tố `gru_`); đổi thành `"lstm"` để train lại bản LSTM.

**Đánh giá** (chỉ dự đoán, chạy được trên CPU):

```powershell
uv run python -m task3_im2latex.evaluate --split val    # kiểm tra, so sánh cấu hình: chạy bao nhiêu lần cũng được
uv run python -m task3_im2latex.evaluate --split test   # kết quả cuối: chỉ chạy 1 lần, sau khi đã chốt mô hình
uv run python -m task3_im2latex.evaluate --split val --beam 5   # beam search thay cho greedy (mặc định --beam 1)
```

Beam search chậm hơn greedy khoảng 3,5 lần (trên CPU, khoảng 22 phút cho mô hình attention trên tập val). Kết quả beam search lưu riêng thành `eval_<split>_beam<k>.json` và `predictions_<split>_beam<k>.json`.

Kết quả ghi vào `artifacts/eval_<split>.json` (chỉ số tổng và theo độ dài công thức) và `artifacts/predictions_<split>.json` (đáp án và dự đoán từng ảnh).

**Hình cho báo cáo** (lưu PNG vào `artifacts/figures/`):

```powershell
uv run python -m task3_im2latex.figures --split val    # hoặc --split test cho bản cuối
uv run python -m task3_im2latex.figures --split test --beam 5   # hình 3-4 cho kết quả beam search
```

Đường loss của 4 mô hình (`training_curves.png`) và attention map của hai bản Model 2 (`attention_map_lstm.png`, `attention_map_gru.png`) chỉ cần artifacts từ Kaggle. Biểu đồ theo độ dài công thức (`by_length_<tag>.png`) và ví dụ đúng/sai (`examples_<tag>.png`) cần chạy `evaluate` với cùng `--split` và `--beam` trước; `<tag>` giống tên file kết quả, ví dụ `test` hoặc `test_beam5`.

## Dữ liệu

Dùng nguyên cách chia của [yuntian-deng/im2latex-100k](https://huggingface.co/datasets/yuntian-deng/im2latex-100k), bản đã cắt sẵn của bộ dữ liệu IM2LATEX-100K (Deng et al., 2017).

| Tập | Số ảnh | Dùng để |
|---|---|---|
| Train | 55.033 | Train mô hình, xây từ điển |
| Val | 6.072 | Chọn epoch tốt nhất, giảm learning rate, dừng sớm, so sánh cấu hình |
| Test | 6.810 | Đánh giá cuối. Bỏ 22 ảnh có nhãn rỗng, còn 6.788 ảnh |

Mọi ảnh đều 320×64, công thức nằm góc trên trái và giữ nguyên tỉ lệ. Ảnh được chuyển sang ảnh xám, không resize. Công thức đã tách sẵn token bằng dấu cách: từ điển gồm 507 token của tập train và 4 token đặc biệt `<pad>`, `<start>`, `<end>`, `<unk>`. Công thức dài nhất trong train và val có 150 token, nên chuỗi dài 152 khi thêm `<start>` và `<end>`. Token không có trong train được thay bằng `<unk>`; val và test chỉ có 8 công thức mỗi tập chứa token như vậy. Riêng `{` và `}` chiếm 33,6% số token. Chi tiết: `eda.py`.

## Mô hình

**Encoder DenseNet**, theo poster của Zheng, Zhou và Hu (Stanford):

- Lớp đầu: conv 3×3, 64 kênh, BN, ReLU, max pooling 2×2.
- 4 khối dense, mỗi khối 4 lớp BN–ReLU–conv 1×1 (4g kênh)–BN–ReLU–conv 3×3 (g kênh), với growth rate g lần lượt là 16, 32, 32, 32. Mỗi lớp nhận đặc trưng của mọi lớp trước nên giữ được chi tiết nhỏ như chỉ số trên và dưới.
- Giữa các khối chỉ có BN và max pooling (2,2), (2,1), (1,2). Ảnh thu nhỏ đúng 8 lần, thành lưới 8×40 với 64 + 4·(16+32+32+32) = 512 kênh.
- Lưới được trải thành 320 vector, chiếu về 512 chiều và cộng vector vị trí học được.
- Mọi lớp BN dùng momentum 0.9. Với mặc định 0.99, mô hình train tốt nhưng khi tự sinh chuỗi lại bỏ qua ảnh (đã kiểm tra trên 8 mẫu: sinh đúng 0/8, đổi sang 0.9 thì 7/8).

**Decoder LSTM** 512 chiều, embedding 256 chiều. Trạng thái đầu lấy từ trung bình 320 vector ảnh. Bản **GRU** thay LSTM bằng GRU cùng kích thước (chỉ có trạng thái h, không có c), ít tham số hơn: 3.525.311 (không attention) và 3.787.456 (attention).

- **Model 1** (4.180.159 tham số): không attention, decoder chỉ thấy ảnh qua trạng thái đầu.
- **Model 2** (4.442.304 tham số): ở mỗi bước, attention kiểu Luong (tích vô hướng, có hệ số scale học được) tính trọng số trên 320 vector ảnh. Vector ngữ cảnh được nối với đầu ra LSTM, qua Dense tanh 512 rồi softmax trên 511 token. Không dùng Bahdanau vì `AdditiveAttention` của Keras tạo mảng batch×151×320×512, khoảng 6 GB với batch 64.

**Train** bằng teacher forcing, cross-entropy bỏ qua `<pad>`, Adam 1e-3, batch 64, tối đa 20 epoch, seed 42. Learning rate giảm một nửa khi `val_loss` không giảm sau 1 epoch (tối thiểu 1e-5). Dừng khi `val_loss` không giảm sau 3 epoch, giữ trọng số có `val_loss` thấp nhất. Trước khi train, mô hình phải học thuộc 128 mẫu để kiểm tra code. **Sinh chuỗi** tối đa 151 bước, bằng greedy (mỗi bước chọn token có xác suất cao nhất) hoặc beam search (mỗi bước giữ k chuỗi có tổng log-xác suất cao nhất, cuối cùng chọn chuỗi có log-xác suất trung bình mỗi token cao nhất để không thiên vị chuỗi ngắn).

## Đánh giá

Đầu ra là chuỗi token chứ không phải số, nên dùng các chỉ số chuẩn của bài toán ảnh sang LaTeX thay cho R², NSE, MAE, RMSE (giảng viên đồng ý cho nhóm tự chọn). Cả ba tính trên chuỗi mô hình tự sinh, theo token, 1 là hoàn hảo:

| Chỉ số | Công thức | Ý nghĩa |
|---|---|---|
| Exact match | $\frac{1}{N}\sum_i \mathbb{1}[\hat y_i = y_i]$ | % công thức đúng hoàn toàn |
| BLEU-4 | $BP \cdot \exp\big(\tfrac14\sum_{n=1}^{4}\log p_n\big)$ | $p_n$: tỉ lệ n-gram dự đoán có trong đáp án, tính trên cả tập. $BP = 1$ nếu tổng độ dài dự đoán $c$ lớn hơn của đáp án $r$, ngược lại $e^{1-r/c}$ |
| Edit similarity | $1-\sum_i ED(y_i,\hat y_i) / \sum_i \max(\lvert y_i\rvert,\lvert \hat y_i\rvert)$ | $ED$: số token phải thêm, xoá hoặc thay (Levenshtein) |

BLEU-4 theo đúng định nghĩa gốc, cho kết quả trùng với `nltk` trừ câu dưới 4 token: `nltk` vẫn cộng 1 vào mẫu số nên một dự đoán đúng hoàn toàn chỉ được 0,88. Exact match theo chuỗi token thấp hơn thực tế vì một công thức có thể viết nhiều cách, ví dụ `\qquad` và bảy lần `\;`, hoặc cặp `{ }` thừa bao ngoài, hiển thị giống hệt nhau.

## Kết quả

Kết quả khi train (tập val, teacher forcing, chỉ để theo dõi):

| | Epoch tốt nhất | `val_loss` | Độ chính xác từng token |
|---|---|---|---|
| Model 1: DenseNet + LSTM | 20/20 | 1,016 | 73,6% |
| Model 1: DenseNet + GRU | 20/20 | 1,024 | 73,5% |
| Model 2: DenseNet + LSTM + attention | 13/16 (dừng sớm) | 0,138 | 96,5% |
| Model 2: DenseNet + GRU + attention | 10/13 (dừng sớm) | 0,137 | 96,5% |

Hai bản Model 1 đến epoch 20 vẫn còn giảm chậm, loss train và val đều cao (khoảng 0,8 và 1,0): mô hình chưa học đủ (underfit). Hai bản Model 2 thì từ khoảng epoch 10, loss train vẫn giảm còn `val_loss` đi ngang (ở epoch tốt nhất, bản LSTM có loss train 0,055 so với val 0,138): khoảng cách train–val rộng dần, nhưng `val_loss` không tăng trở lại nên nhóm coi là chấp nhận được; dừng sớm đã giữ trọng số của epoch có `val_loss` thấp nhất. Bản GRU đạt mức tương đương bản LSTM nhưng sớm hơn 3 epoch.

Đánh giá trên tập val (6.072 ảnh). Dùng để so sánh và kiểm tra, không phải kết quả cuối:

| | Sinh chuỗi | Exact match | BLEU-4 | Edit similarity |
|---|---|---|---|---|
| Model 1: DenseNet + LSTM | greedy | 0,6% | 0,388 | 0,434 |
| | beam 5 | 0,9% | 0,400 | 0,446 |
| Model 1: DenseNet + GRU | greedy | 0,5% | 0,396 | 0,442 |
| | beam 5 | 0,9% | 0,407 | 0,452 |
| Model 2: DenseNet + LSTM + attention | greedy | 41,0% | 0,892 | 0,918 |
| | beam 5 | 42,2% | 0,897 | 0,926 |
| Model 2: DenseNet + GRU + attention | greedy | 39,7% | 0,890 | 0,915 |
| | beam 5 | 40,9% | 0,894 | 0,923 |

Exact match của Model 2 (LSTM) giảm từ 64% (công thức 1–20 token) xuống 6% (trên 100 token). 19,5% công thức val chỉ sai 1–2 token. Beam 5 sửa đúng thêm 117 công thức nhưng làm sai 47 công thức vốn đúng với greedy (bản GRU: 106 và 31); phần lợi rõ hơn ở công thức dài.

**Kết quả cuối trên tập test** (6.788 ảnh). Cấu hình chốt trên val trước khi chạy test: 4 mô hình với trọng số của epoch có `val_loss` thấp nhất, mỗi mô hình sinh chuỗi bằng cả greedy và beam 5. Test chỉ chạy 1 lần, không chọn gì dựa trên kết quả test.

| | Sinh chuỗi | Exact match | BLEU-4 | Edit similarity |
|---|---|---|---|---|
| Model 1: DenseNet + LSTM | greedy | 0,9% | 0,392 | 0,435 |
| | beam 5 | 1,1% | 0,402 | 0,446 |
| Model 1: DenseNet + GRU | greedy | 0,8% | 0,401 | 0,445 |
| | beam 5 | 1,0% | 0,409 | 0,452 |
| Model 2: DenseNet + LSTM + attention | greedy | 40,0% | 0,892 | 0,917 |
| | beam 5 | **40,9%** | **0,896** | **0,926** |
| Model 2: DenseNet + GRU + attention | greedy | 39,5% | 0,889 | 0,914 |
| | beam 5 | 40,7% | 0,895 | 0,924 |

Nhận xét:

- **Attention là yếu tố quyết định.** Không có attention, decoder chỉ thấy ảnh qua trạng thái đầu nên gần như không sinh đúng công thức nào (khoảng 1%), edit similarity khoảng 0,44. Có attention, exact match lên khoảng 40% và edit similarity khoảng 0,92.
- **LSTM và GRU gần như ngang nhau.** Chênh lệch dưới 0,5 điểm % exact match và không quá 0,01 BLEU-4 / edit similarity: bản LSTM nhỉnh hơn ở Model 2, bản GRU nhỉnh hơn ở Model 1. Mức chênh này quá nhỏ để kết luận bên nào tốt hơn. GRU ít tham số hơn (3,79 triệu so với 4,44 triệu ở Model 2) và đạt `val_loss` tốt nhất sớm hơn 3 epoch.
- **Beam 5 tốt hơn greedy ở cả 4 mô hình, cả 3 chỉ số.** Với Model 2, exact match tăng 0,9 (LSTM) và 1,1 (GRU) điểm %: beam sửa đúng thêm 120 công thức nhưng làm sai 56 (LSTM) và 42 (GRU) công thức vốn đúng với greedy. Đổi lại, beam chậm hơn khoảng 3,5 lần.
- **Công thức càng dài càng khó.** Exact match của Model 2 (LSTM, greedy) giảm từ 65% (1–20 token) xuống 3% (trên 100 token), nhưng edit similarity chỉ giảm từ 0,92 xuống 0,78: công thức dài vẫn đúng phần lớn, chỉ khó đúng hoàn toàn. 21% công thức test chỉ sai 1–2 token.
- **Kết quả test khớp với val** (exact match chênh không quá 1,3 điểm %), nên việc chọn epoch và so sánh trên val không làm kết quả bị lạc quan quá mức.

Cấu hình tốt nhất: Model 2 (DenseNet + LSTM + attention) với beam 5. Hình cho báo cáo: `artifacts/figures/` (`by_length_test*.png`, `examples_test*.png`, `training_curves.png`, `attention_map_*.png`).

## Tài liệu tham khảo

- Y. Deng, A. Kanervisto, J. Ling, A. M. Rush. *Image-to-Markup Generation with Coarse-to-Fine Attention*. ICML 2017. [arXiv:1609.04938](https://arxiv.org/abs/1609.04938)
- J. Zheng, Z. Zhou, Z. Hu. *Image To LaTeX: A Neural Network Approach*. Poster, Stanford University.
- G. Huang, Z. Liu, L. van der Maaten, K. Q. Weinberger. *Densely Connected Convolutional Networks*. CVPR 2017. [arXiv:1608.06993](https://arxiv.org/abs/1608.06993)
- M.-T. Luong, H. Pham, C. D. Manning. *Effective Approaches to Attention-based Neural Machine Translation*. EMNLP 2015. [arXiv:1508.04025](https://arxiv.org/abs/1508.04025)
- K. Papineni, S. Roukos, T. Ward, W.-J. Zhu. *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL 2002.
