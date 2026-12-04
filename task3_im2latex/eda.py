from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model import ARTIFACTS, load_data

FIGURES = ARTIFACTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
SPLITS = ["train", "val", "test"]
COLORS = {"train": "#2a78d6", "val": "#eb6834", "test": "#1baf7a"}

ds = load_data()
tokens = {}
lengths = {}
for s in SPLITS:
    tokens[s] = [f.split() for f in ds[s]["formula"]]
    lengths[s] = np.array([len(t) for t in tokens[s]])

# 1. Số mẫu và độ dài công thức (số token)
for s in SPLITS:
    n = lengths[s]
    print(s)
    print("  so cong thuc:", len(n))
    print("  do dai trung binh:", round(n.mean(), 1), "| dai nhat:", n.max())
    print("  phan vi 50/90/95/99:", np.percentile(n, [50, 90, 95, 99]))
    print("  cong thuc rong:", (n == 0).sum(), "| dai hon 150 token:", (n > 150).sum())

plt.figure(figsize=(9, 4))
for s in SPLITS:
    plt.hist(lengths[s], bins=range(0, 156, 5), density=True, histtype="step", linewidth=2, color=COLORS[s], label=s)
plt.title("Formula length distribution", loc="left")
plt.xlabel("Formula length (tokens)")
plt.ylabel("Density")
plt.legend(frameon=False)
plt.grid(axis="y", alpha=0.3)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.savefig(FIGURES / "eda_lengths.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Từ điển token (xây từ tập train)
train_tokens = [t for f in tokens["train"] for t in f]
counts = Counter(train_tokens)
print("so token khac nhau trong train:", len(counts))
print("so token xuat hien duoi 10 lan:", sum(1 for c in counts.values() if c < 10))
print("ti le { va } trong train:", round((counts["{"] + counts["}"]) / len(train_tokens) * 100, 1), "%")

for s in ["val", "test"]:
    unseen = set()       # token có trong tập này nhưng không có trong train
    n_formulas = 0       # số công thức chứa token như vậy
    for f in tokens[s]:
        new = [t for t in f if t not in counts]
        if new:
            unseen.update(new)
            n_formulas += 1
    print(s, "- token khong co trong train:", len(unseen), "| nam trong", n_formulas, "cong thuc:", sorted(unseen))

top = counts.most_common(30)     # 30 token hay gặp nhất: [(token, số lần), ...]
names = [t for t, _ in top]
values = [c for _, c in top]
plt.figure(figsize=(11, 4))
plt.bar(names, values, color=COLORS["train"])
plt.xticks(rotation=60)
plt.title("30 most frequent tokens (train)", loc="left")
plt.ylabel("Occurrences")
plt.grid(axis="y", alpha=0.3)
plt.gca().spines[["top", "right"]].set_visible(False)
plt.savefig(FIGURES / "eda_top_tokens.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Ảnh: kích thước và chế độ màu của 1000 ảnh ngẫu nhiên mỗi tập, và 3 ảnh mẫu
rng = np.random.default_rng(0)
for s in SPLITS:
    idx = rng.choice(len(ds[s]), 1000, replace=False)
    images = ds[s].select(idx)["image"]
    sizes = Counter([(im.size, im.mode) for im in images])
    print(s, "- (kich thuoc, che do mau) cua 1000 anh:", sizes)

# 3 ảnh mẫu của tập train: công thức dài khoảng 15 token, dài bằng trung vị, và dài nhất
train_len = lengths["train"]
short_i = int(np.argmin(np.abs(train_len - 15)))
median_i = int(np.argmin(np.abs(train_len - np.median(train_len))))
longest_i = int(np.argmax(train_len))
fig, axes = plt.subplots(3, 1, figsize=(10, 6))
for ax, i in zip(axes, [short_i, median_i, longest_i]):
    ax.imshow(ds["train"][i]["image"])
    ax.set_title(f"train[{i}] - {train_len[i]} tokens", loc="left", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    print(f"train[{i}]:", ds["train"][i]["formula"])
plt.savefig(FIGURES / "eda_samples.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved to", FIGURES)