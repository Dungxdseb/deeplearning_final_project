"""Task 3: đánh giá Model 1 (không attention) và Model 2 (attention) bằng exact match, BLEU-4, edit distance.

Chạy từ thư mục gốc, sau khi đã có task3_im2latex/artifacts/ (train trên Kaggle):
  python -m task3_im2latex.evaluate --split val    # kiểm tra code, so sánh cấu hình: chạy bao nhiêu lần cũng được
  python -m task3_im2latex.evaluate --split test   # đánh giá cuối cùng: chỉ chạy 1 lần, khi đã chốt mô hình
  python -m task3_im2latex.evaluate --split val --beam 5   # beam search thay cho greedy (mặc định --beam 1 = greedy)
Chỉ dự đoán, không train, nên chạy được trên CPU. Kết quả beam search lưu riêng: eval_<split>_beam<k>.json.
"""
import argparse
import json
import math
import time
from collections import Counter

from .train import ARTIFACTS, beam_search_decode, build_models, greedy_decode, load_data, to_gray_array

# tên mô hình: (loại RNN, có attention). Mô hình chưa có trọng số trong artifacts/ sẽ được bỏ qua.
MODELS = {
    "no_attention": ("lstm", False),       # Model 1
    "attention": ("lstm", True),           # Model 2
    "gru_no_attention": ("gru", False),    # Model 1, decoder GRU
    "gru_attention": ("gru", True),        # Model 2, decoder GRU
}
LENGTH_BINS = [(1, 20), (21, 40), (41, 60), (61, 80), (81, 100), (101, None)]


def edit_distance(a, b):
    # Số thao tác thêm / xoá / thay token ít nhất để biến a thành b (Levenshtein).
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def corpus_bleu4(references, hypotheses):
    # BLEU-4 cấp corpus (Papineni et al., 2002), mỗi mẫu 1 đáp án, không smoothing:
    # trung bình nhân độ chính xác n-gram (n = 1..4), nhân hệ số phạt khi dự đoán ngắn hơn đáp án.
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


def score(references, hypotheses):
    # references, hypotheses: danh sách công thức, mỗi công thức là list token.
    distance = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    longest = sum(max(len(r), len(h)) for r, h in zip(references, hypotheses))
    return {
        "n": len(references),
        "exact_match": sum(r == h for r, h in zip(references, hypotheses)) / len(references),
        "bleu4": corpus_bleu4(references, hypotheses),
        # 1 - tổng khoảng cách / tổng độ dài chuỗi dài hơn (như Deng et al.): 1 là khớp hoàn toàn.
        "edit_similarity": 1 - distance / longest,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--beam", type=int, default=1, help="1 = greedy, lớn hơn 1 = beam search với beam size này")
    args = parser.parse_args()
    split, beam = args.split, args.beam
    tag = split if beam == 1 else f"{split}_beam{beam}"

    ds = load_data()[split]
    id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
    formulas = list(ds["formula"])
    keep = [i for i, f in enumerate(formulas) if f.split()]   # bỏ công thức rỗng (22 mẫu ở test): không có đáp án
    references = [formulas[i].split() for i in keep]
    lengths = [len(r) for r in references]
    images = to_gray_array(ds)[keep]
    print(f"{split}: {len(keep)} samples ({len(formulas) - len(keep)} empty formulas dropped), "
          f"{'greedy' if beam == 1 else f'beam search (beam size {beam})'}")

    results = {}
    predictions = {"index": keep, "reference": [" ".join(r) for r in references]}
    for name, (cell, use_attention) in MODELS.items():
        weights = ARTIFACTS / f"{name}.weights.h5"
        if not weights.exists():
            print(f"{name}: no weights in artifacts/, skipped")
            continue
        start = time.time()
        model, encoder, decoder_step = build_models(use_attention, len(id_to_token), cell)
        model.load_weights(str(weights))
        if beam == 1:
            decoded = greedy_decode(encoder, decoder_step, images, id_to_token)
        else:
            decoded = beam_search_decode(encoder, decoder_step, images, id_to_token, beam)
        hypotheses = [p.split() for p in decoded]
        predictions[name] = [" ".join(h) for h in hypotheses]

        results[name] = score(references, hypotheses)
        results[name]["by_length"] = {}
        for low, high in LENGTH_BINS:
            idx = [i for i, n in enumerate(lengths) if n >= low and (high is None or n <= high)]
            label = f"{low}-{high}" if high else f">{low - 1}"
            results[name]["by_length"][label] = score([references[i] for i in idx], [hypotheses[i] for i in idx])
        r = results[name]
        print(f"{name}: exact match {r['exact_match']:.4f} | BLEU-4 {r['bleu4']:.4f} | "
              f"edit similarity {r['edit_similarity']:.4f} ({time.time() - start:.0f}s)")

    (ARTIFACTS / f"eval_{tag}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (ARTIFACTS / f"predictions_{tag}.json").write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")
    print("Saved to", ARTIFACTS)


if __name__ == "__main__":
    main()
