# Task 3 (im2latex-100k): vẽ hình cho báo cáo, lưu PNG vào artifacts/figures/.
# Chạy từ thư mục gốc: python task3_im2latex/figures.py
# Đường loss cần history; attention map cần trọng số, vocab và một ảnh val.
import json

import matplotlib
matplotlib.use("Agg")   # chỉ lưu file, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np

from data import END, load_data
from model import ARTIFACTS
from predict import Predictor

FIGURES = ARTIFACTS / "figures"
LABELS = {"no_attention": "Model 1: DenseNet + LSTM", "gru_no_attention": "Model 1: DenseNet + GRU",
          "attention": "Model 2: DenseNet + LSTM + attention", "gru_attention": "Model 2: DenseNet + GRU + attention"}
# màu theo có / không attention
COLORS = {"attention": "#2a78d6", "no_attention": "#eb6834", "gru_attention": "#2a78d6", "gru_no_attention": "#eb6834"}


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


def training_curves():
    # Hình 1: loss và độ chính xác từng token qua các epoch, hàng trên decoder LSTM, hàng dưới GRU.
    # Nét liền: train, nét đứt: val. Chấm tròn: epoch có val_loss thấp nhất (trọng số dùng để đánh giá).
    histories = {name: json.loads((ARTIFACTS / f"history_{name}.json").read_text()) for name in LABELS}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey="col")
    for row, cell, names in [(0, "LSTM", ["no_attention", "attention"]), (1, "GRU", ["gru_no_attention", "gru_attention"])]:
        for col, key, title in [(0, "loss", "Loss"), (1, "masked_accuracy", "Token accuracy (teacher forcing)")]:
            ax = axes[row, col]
            for name in names:
                h = histories[name]
                epochs = range(1, len(h[key]) + 1)
                best = int(np.argmin(h["val_loss"]))
                ax.plot(epochs, h[key], color=COLORS[name], linewidth=2, label=f"{LABELS[name]} - train")
                ax.plot(epochs, h[f"val_{key}"], color=COLORS[name], linewidth=2, linestyle="--", label=f"{LABELS[name]} - val")
                ax.plot(best + 1, h[f"val_{key}"][best], "o", color=COLORS[name], markersize=8)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.set_title(f"{title} - {cell} decoder", loc="left")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.3)
        axes[row, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    save(fig, "training_curves.png")


def attention_maps():
    ds = load_data()
    # Hình 2: chỗ Model 2 "nhìn" trên ảnh khi sinh 12 token đầu (1 ảnh của tập val), cho bản LSTM và bản GRU.
    example = ds["val"][2]
    image = np.asarray(example["image"].convert("L"))[:, :, None]
    print("attention example TRUE:", " ".join(example["formula"].split()))
    for cell, name in [("lstm", "attention"), ("gru", "gru_attention")]:
        predictor = Predictor(name)
        tokens, maps = [], []
        for token, scores in predictor.greedy_steps(image[None], max_steps=12):
            if token[0] == END:
                break
            tokens.append(predictor.vocab[token[0]])
            maps.append(scores[0, 0].reshape(8, 40))
        print(f"{name} PRED (first 12 tokens):", " ".join(tokens))

        rows = max(1, (len(tokens) + 1) // 2)
        fig, axes = plt.subplots(rows, 2, figsize=(12, 1.4 * rows), squeeze=False)
        for step, (ax, tok, att) in enumerate(zip(axes.flat, tokens, maps), 1):
            ax.imshow(image[:, :, 0], cmap="gray")
            ax.imshow(np.kron(att, np.ones((8, 8))), cmap="Oranges", alpha=0.6)   # phóng lưới 8x40 lên 64x320
            ax.set_title(f"step {step}: {tok}".replace("$", r"\$"), loc="left", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in axes.flat[len(tokens):]:
            ax.axis("off")
        save(fig, f"attention_map_{cell}.png")


def main():
    training_curves()
    attention_maps()


if __name__ == "__main__":
    main()
