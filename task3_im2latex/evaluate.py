import math
from collections import Counter
import numpy as np
from data import SEQ_LEN, START, END, load_data, build_vocab, to_images
from model import ARTIFACTS, build_models

MODELS = {"no_attention": ("lstm", False), "attention": ("lstm", True),
          "gru_no_attention": ("gru", False), "gru_attention": ("gru", True)}
LENGTH_BINS = {"1-20": (1, 20), "21-40": (21, 40), "41-60": (41, 60),
               "61-80": (61, 80), "81-100": (81, 100), ">100": (101, 1000)}

def decode(encoder, decoder_step, images, vocab, k):
    results = []
    batch_size = 320 // k
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        b = len(feats)
        feats = np.repeat(feats, k, axis=0)
        states = [np.repeat(s, k, axis=0) for s in states]
        token = np.full((b * k, 1), START, dtype="int32")
        scores = np.tile([0.0] + [-np.inf] * (k - 1), b)
        finished = np.zeros(b * k, dtype=bool)
        lengths = np.zeros(b * k)
        history = np.zeros((b * k, 0), dtype="int32")
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token, feats] + states)
            logits = outputs[0][:, 0].astype("float64")
            logits -= logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            logp[finished] = -np.inf
            logp[finished, END] = 0.0  # chuỗi đã kết thúc chỉ được nối thêm <end>, điểm không đổi
            total = (scores[:, None] + logp).reshape(b, -1)
            best = np.argsort(-total, axis=1)[:, :k]
            parent = (best // len(vocab) + np.arange(b)[:, None] * k).ravel()
            token = (best % len(vocab)).reshape(-1, 1).astype("int32")
            scores = np.take_along_axis(total, best, axis=1).ravel()
            history = np.concatenate([history[parent], token], axis=1)
            lengths = lengths[parent] + ~finished[parent]
            finished = finished[parent] | (token[:, 0] == END)
            states = [s[parent] for s in outputs[1:]]
            if finished.all():
                break

        best_beam = (scores / lengths).reshape(b, k).argmax(axis=1) + np.arange(b) * k
        for ids in history[best_beam]:
            tokens = []
            for i in ids:
                if i == END:
                    break
                if i != START:
                    tokens.append(vocab[i])
            results.append(tokens)
    return results

def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]

def corpus_bleu4(references, hypotheses):
    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    for ref, hyp in zip(references, hypotheses):
        for n in range(1, 5):
            ref_ngrams = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            hyp_ngrams = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            matches[n - 1] += sum(min(c, ref_ngrams[g]) for g, c in hyp_ngrams.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    if min(matches) == 0:
        return 0.0
    ref_len = sum(len(r) for r in references)
    hyp_len = sum(len(h) for h in hypotheses)
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals)) / 4
    return brevity * math.exp(log_precision)

def report(label, references, hypotheses):
    exact = sum(r == h for r, h in zip(references, hypotheses)) / len(references)
    distance = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    longest = sum(max(len(r), len(h)) for r, h in zip(references, hypotheses))
    print(f"{label:35} n={len(references):5}  exact_match={exact:.4f}  "
          f"bleu4={corpus_bleu4(references, hypotheses):.4f}  edit_similarity={1 - distance / longest:.4f}")

ds = load_data()
vocab = build_vocab(ds["train"]["formula"])
formulas = ds["test"]["formula"]
keep = [i for i, f in enumerate(formulas) if f.split()]  # bỏ 22 công thức rỗng
references = [formulas[i].split() for i in keep]
images = to_images(ds["test"])[keep]

for name, (cell, use_attention) in MODELS.items():
    model, encoder, decoder_step = build_models(cell, use_attention, len(vocab))
    model.load_weights(ARTIFACTS / f"{name}.weights.h5")
    for k in (1, 5):
        hypotheses = decode(encoder, decoder_step, images, vocab, k)
        method = name + (" greedy" if k == 1 else " beam 5")
        report(method, references, hypotheses)
        for label, (low, high) in LENGTH_BINS.items():
            idx = [i for i, r in enumerate(references) if low <= len(r) <= high]
            report(f"{method} {label}", [references[i] for i in idx], [hypotheses[i] for i in idx])