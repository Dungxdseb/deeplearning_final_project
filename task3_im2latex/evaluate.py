# Task 3: đánh giá 4 mô hình đã train trên tập test bằng exact match, BLEU-4, edit similarity.
# Chỉ dự đoán, không train, nên chạy được trên CPU. Kết quả lưu vào artifacts/eval_<tag>.json.
import json
import math
import time
from collections import Counter

from model import ARTIFACTS, load_data, to_gray_array, build_models, greedy_decode, beam_search_decode

BEAM = 1          # 1: greedy; lớn hơn 1: beam search với beam size này
TAG = "test" if BEAM == 1 else f"test_beam{BEAM}"
MODELS = {
    "no_attention": ("lstm", False),       # Model 1
    "attention": ("lstm", True),           # Model 2
    "gru_no_attention": ("gru", False),
    "gru_attention": ("gru", True),
}
LENGTH_BINS = {"1-20": (1, 20), "21-40": (21, 40), "41-60": (41, 60),
               "61-80": (61, 80), "81-100": (81, 100), ">100": (101, 1000)}


def edit_distance(a, b):
    # số token ít nhất phải thêm, xoá hoặc thay để biến a thành b (Levenshtein)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def corpus_bleu4(references, hypotheses):
    # BLEU-4 trên cả tập (Papineni et al., 2002): trung bình nhân độ chính xác n-gram (n = 1..4),
    # nhân hệ số phạt nếu dự đoán ngắn hơn đáp án
    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    for ref, hyp in zip(references, hypotheses):
        for n in range(1, 5):
            ref_ngrams = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            # n-gram đoán đúng, mỗi n-gram không tính quá số lần nó có trong đáp án
            matches[n - 1] += sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    if min(matches) == 0:
        return 0.0
    ref_len = sum(len(r) for r in references)
    hyp_len = sum(len(h) for h in hypotheses)
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals)) / 4
    return brevity * math.exp(log_precision)


def score(references, hypotheses):
    distance = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    longest = sum(max(len(r), len(h)) for r, h in zip(references, hypotheses))
    return {
        "n": len(references),
        "exact_match": sum(r == h for r, h in zip(references, hypotheses)) / len(references),
        "bleu4": corpus_bleu4(references, hypotheses),
        "edit_similarity": 1 - distance / longest,
    }


# load the dataset
ds = load_data()["test"]
id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
formulas = list(ds["formula"])
keep = [i for i, f in enumerate(formulas) if f.split()]   # bỏ 22 công thức rỗng: không có đáp án để so
y_true = [formulas[i].split() for i in keep]
lengths = [len(r) for r in y_true]
X = to_gray_array(ds)[keep]
print("Test:", len(keep), "anh | bo", len(formulas) - len(keep), "cong thuc rong | beam size:", BEAM)

# dự đoán và tính chỉ số trên cả tập và theo độ dài công thức
results = {}
for name, (cell, use_attention) in MODELS.items():
    start = time.time()
    model, encoder, decoder_step = build_models(cell, use_attention, len(id_to_token))
    model.load_weights(str(ARTIFACTS / f"{name}.weights.h5"))
    if BEAM == 1:
        y_pred = greedy_decode(encoder, decoder_step, X, id_to_token)
    else:
        y_pred = beam_search_decode(encoder, decoder_step, X, id_to_token, BEAM)
    y_pred = [p.split() for p in y_pred]

    results[name] = score(y_true, y_pred)
    results[name]["by_length"] = {}
    for label, (low, high) in LENGTH_BINS.items():
        idx = [i for i, n in enumerate(lengths) if low <= n <= high]
        results[name]["by_length"][label] = score([y_true[i] for i in idx], [y_pred[i] for i in idx])
    r = results[name]
    print(name, "| exact match", round(r["exact_match"], 4), "| BLEU-4", round(r["bleu4"], 4),
          "| edit similarity", round(r["edit_similarity"], 4), "|", round(time.time() - start), "s")

(ARTIFACTS / f"eval_{TAG}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved to", ARTIFACTS)
