"""Task 3: phân tích dữ liệu im2latex-100k (EDA). In thống kê và lưu hình vào artifacts/figures/eda_*.png.

Chạy từ thư mục gốc:  python -m task3_im2latex.eda
"""
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from .figures import FIGURES, save, style
from .train import load_data

SPLITS = ["train", "val", "test"]
COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    ds = load_data()
    tokens = {s: [f.split() for f in ds[s]["formula"]] for s in SPLITS}   # công thức đã tách token bằng dấu cách
    lengths = {s: np.array([len(t) for t in tokens[s]]) for s in SPLITS}

    # 1. Số mẫu và độ dài công thức (số token).
    print(f"{'split':6s}{'n':>7s}{'mean':>7s}{'p50':>5s}{'p90':>5s}{'p95':>5s}{'p99':>6s}{'max':>5s}{'empty':>7s}{'>150':>6s}")
    for s in SPLITS:
        n = lengths[s]
        p50, p90, p95, p99 = np.percentile(n, [50, 90, 95, 99])
        print(f"{s:6s}{len(n):7d}{n.mean():7.1f}{p50:5.0f}{p90:5.0f}{p95:5.0f}{p99:6.1f}{n.max():5d}"
              f"{(n == 0).sum():7d}{(n > 150).sum():6d}")
    fig, ax = plt.subplots(figsize=(9, 4))
    for s in SPLITS:
        ax.hist(lengths[s], bins=range(0, 156, 5), density=True, histtype="step", linewidth=2, color=COLORS[s], label=s)
    ax.set_xlabel("Formula length (tokens)")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    style(ax, "Formula length distribution")
    save(fig, "eda_lengths.png")

    # 2. Từ điển token (xây từ tập train).
    counts = Counter(t for f in tokens["train"] for t in f)
    print("vocabulary size (train):", len(counts))
    print("tokens seen fewer than 10 times:", sum(c < 10 for c in counts.values()))
    print(f"share of '{{' and '}}' among all train tokens: {(counts['{'] + counts['}']) / sum(counts.values()):.1%}")
    for s in ["val", "test"]:
        unseen = Counter(t for f in tokens[s] for t in f if t not in counts)
        n_formulas = sum(any(t not in counts for t in f) for f in tokens[s])
        print(f"{s}: {len(unseen)} tokens not in train, found in {n_formulas} formulas: {list(unseen)}")
    top = counts.most_common(30)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar([t for t, _ in top], [c for _, c in top], color=COLORS["train"])
    ax.set_ylabel("Occurrences")
    ax.tick_params(axis="x", rotation=60)
    style(ax, "30 most frequent tokens (train)")
    save(fig, "eda_top_tokens.png")

    # 3. Ảnh: kích thước, chế độ màu (1000 ảnh ngẫu nhiên mỗi tập) và ảnh mẫu.
    rng = np.random.default_rng(0)
    for s in SPLITS:
        idx = rng.choice(len(ds[s]), 1000, replace=False)
        print(s, "image size/mode of 1000 random samples:", Counter((im.size, im.mode) for im in ds[s].select(idx)["image"]))
    train_len = lengths["train"]
    picks = [int(np.argmin(np.abs(train_len - n))) for n in (15, np.median(train_len))] + [int(np.argmax(train_len))]
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 6))
    for ax, i in zip(axes, picks):
        ax.imshow(ds["train"][i]["image"])
        ax.set_title(f"train[{i}] - {train_len[i]} tokens", loc="left", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        print(f"train[{i}]:", ds["train"][i]["formula"])
    save(fig, "eda_samples.png")


if __name__ == "__main__":
    main()
