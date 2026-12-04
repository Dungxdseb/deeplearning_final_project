# Task 3 (im2latex-100k): đánh giá 4 mô hình đã train bằng exact match, BLEU-4, edit similarity.
# Chạy từ thư mục gốc: python task3_im2latex/evaluate.py (chỉ dự đoán, không train, chạy được trên CPU).
# Đổi SPLIT và BEAM bên dưới. Kết quả lưu vào artifacts/eval_<tag>.json và artifacts/predictions_<tag>.json.
import json
import math
import time
from collections import Counter

from model import ARTIFACTS, beam_search_decode, build_models, greedy_decode, load_data, to_gray_array

SPLIT = "val"     # "val": kiểm tra, so sánh (chạy bao nhiêu lần cũng được); "test": kết quả cuối, chỉ chạy 1 lần
BEAM = 1          # 1: greedy; lớn hơn 1: beam search với beam size này
TAG = SPLIT if BEAM == 1 else f"{SPLIT}_beam{BEAM}"      # tên file kết quả, ví dụ val, test_beam5
# tên mô hình: (loại RNN, có attention)
MODELS = {
    "no_attention": ("lstm", False),       # Model 1
    "attention": ("lstm", True),           # Model 2
    "gru_no_attention": ("gru", False),    # Model 1, decoder GRU
    "gru_attention": ("gru", True),        # Model 2, decoder GRU
}
LENGTH_BINS = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, None)]


# số thao tác thêm / xoá / thay token ít nhất để biến a thành b (Levenshtein)
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


# BLEU-4 trên cả tập (Papineni et al., 2002), mỗi mẫu 1 đáp án, không smoothing:
# trung bình nhân độ chính xác n-gram (n = 1..4), nhân hệ số phạt khi dự đoán ngắn hơn đáp án
def corpus_bleu4(references, hypotheses):
    matches, totals = [0] * 4, [0] * 4
    for ref, hyp in zip(references, hypotheses):
        for n in range(1, 5):
            ref_ngrams = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            matches[n - 1] += sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    if min(matches) == 0:
        return 0.0
    ref_len, hyp_len = sum(map(len, references)), sum(map(len, hypotheses))
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return brevity * math.exp(sum(math.log(m / t) for m, t in zip(matches, totals)) / 4)


# 3 chỉ số cho một danh sách công thức (mỗi công thức là list token)
def score(references, hypotheses):
    distance = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    longest = sum(max(len(r), len(h)) for r, h in zip(references, hypotheses))
    return {
        "n": len(references),
        "exact_match": sum(r == h for r, h in zip(references, hypotheses)) / len(references),
        "bleu4": corpus_bleu4(references, hypotheses),
        "edit_similarity": 1 - distance / longest,   # như Deng et al.: 1 là khớp hoàn toàn
    }


# load the dataset
ds = load_data()[SPLIT]
id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
formulas = list(ds["formula"])
keep = [i for i, f in enumerate(formulas) if f.split()]   # bỏ công thức rỗng (22 mẫu ở test): không có đáp án
y_true = [formulas[i].split() for i in keep]
lengths = [len(r) for r in y_true]
X = to_gray_array(ds)[keep]
print(f"{SPLIT}: {len(keep)} samples ({len(formulas) - len(keep)} empty formulas dropped), "
      f"{'greedy' if BEAM == 1 else f'beam search (beam size {BEAM})'}")

# dự đoán và tính chỉ số cho từng mô hình: trên cả tập và theo độ dài công thức
results = {}
predictions = {"index": keep, "reference": [" ".join(r) for r in y_true]}
for name, (cell, use_attention) in MODELS.items():
    start = time.time()
    model, encoder, decoder_step = build_models(cell, use_attention, len(id_to_token))
    model.load_weights(str(ARTIFACTS / f"{name}.weights.h5"))
    if BEAM == 1:
        y_pred = greedy_decode(encoder, decoder_step, X, id_to_token)
    else:
        y_pred = beam_search_decode(encoder, decoder_step, X, id_to_token, BEAM)
    y_pred = [p.split() for p in y_pred]
    predictions[name] = [" ".join(p) for p in y_pred]

    results[name] = score(y_true, y_pred)
    results[name]["by_length"] = {}
    for low, high in LENGTH_BINS:
        idx = [i for i, n in enumerate(lengths) if n >= low and (high is None or n <= high)]
        label = f"{low}-{high}" if high else f">{low - 1}"
        results[name]["by_length"][label] = score([y_true[i] for i in idx], [y_pred[i] for i in idx])
    r = results[name]
    print(f"{name}: exact match {r['exact_match']:.4f} | BLEU-4 {r['bleu4']:.4f} | "
          f"edit similarity {r['edit_similarity']:.4f} ({time.time() - start:.0f}s)")

(ARTIFACTS / f"eval_{TAG}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
(ARTIFACTS / f"predictions_{TAG}.json").write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
print("Saved to", ARTIFACTS)
