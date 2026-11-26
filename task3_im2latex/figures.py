"""Task 3: vẽ hình cho báo cáo, lưu PNG vào task3_im2latex/artifacts/figures/.

Chạy từ thư mục gốc:
  python -m task3_im2latex.figures --split val    # trước khi chốt mô hình
  python -m task3_im2latex.figures --split test   # bản cuối, sau khi đã chạy evaluate --split test
Hình 1-2 (đường loss, attention map) chỉ cần artifacts từ Kaggle.
Hình 3-4 (kết quả theo độ dài, ví dụ đúng/sai) cần chạy evaluate với cùng --split trước.
"""
import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")   # chỉ lưu file, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np

from .train import ARTIFACTS, END, START, build_models, load_data

FIGURES = ARTIFACTS / "figures"
LABELS = {"no_attention": "Model 1: DenseNet + LSTM", "attention": "Model 2: DenseNet + LSTM + attention"}
COLORS = {"attention": "#2a78d6", "no_attention": "#eb6834"}


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


def plot_training():
    # Hình 1: loss và độ chính xác từng token qua các epoch. Nét liền: train, nét đứt: val.
    # Chấm tròn: epoch có val_loss thấp nhất, trọng số của epoch này được dùng để đánh giá.
    histories = {name: json.loads((ARTIFACTS / f"history_{name}.json").read_text()) for name in LABELS}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ["loss", "masked_accuracy"], ["Loss", "Token accuracy (teacher forcing)"]):
        for name, h in histories.items():
            epochs = range(1, len(h[key]) + 1)
            best = int(np.argmin(h["val_loss"]))
            ax.plot(epochs, h[key], color=COLORS[name], linewidth=2, label=f"{LABELS[name]} - train")
            ax.plot(epochs, h[f"val_{key}"], color=COLORS[name], linewidth=2, linestyle="--", label=f"{LABELS[name]} - val")
            ax.plot(best + 1, h[f"val_{key}"][best], "o", color=COLORS[name], markersize=8)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        style(ax, title)
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "training_curves.png")


def attend(encoder, decoder_step, image, id_to_token, max_steps=40):
    # Sinh từng token cho 1 ảnh, giữ lại điểm attention (lưới 8x40) của từng bước.
    feats, h, c = encoder.predict_on_batch(image[None])
    token, tokens, maps = np.array([[START]], dtype="int32"), [], []
    for _ in range(max_steps):
        logits, h, c, scores = decoder_step.predict_on_batch([token, feats, h, c])
        token = logits[:, -1].argmax(axis=-1).astype("int32")[:, None]
        if token[0, 0] == END:
            break
        tokens.append(id_to_token[token[0, 0]])
        maps.append(scores[0, 0].reshape(8, 40))
    return tokens, maps


def plot_attention(ds, id_to_token, idx=2, n_steps=12):
    # Hình 2: chỗ Model 2 "nhìn" trên ảnh khi sinh từng token (ảnh lấy từ tập val).
    model, encoder, decoder_step = build_models(True, len(id_to_token))
    model.load_weights(str(ARTIFACTS / "attention.weights.h5"))
    example = ds["val"][idx]
    image = np.asarray(example["image"].convert("L"))[:, :, None]
    tokens, maps = attend(encoder, decoder_step, image, id_to_token)
    print("attention example TRUE:", " ".join(example["formula"].split()))
    print("attention example PRED:", " ".join(tokens))

    n = min(n_steps, len(tokens))
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 1.4 * rows))
    for step, (ax, token, att) in enumerate(zip(axes.flat, tokens, maps), 1):
        ax.imshow(image[:, :, 0], cmap="gray")
        ax.imshow(np.kron(att, np.ones((8, 8))), cmap="Oranges", alpha=0.6)   # phóng lưới 8x40 lên 64x320
        ax.set_title(f"step {step}: {token}".replace("$", r"\$"), loc="left", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[n:]:
        ax.axis("off")
    save(fig, "attention_map.png")


def plot_by_length(results, split):
    # Hình 3: exact match và edit similarity theo độ dài công thức.
    bins = list(results["attention"]["by_length"])
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ["exact_match", "edit_similarity"], ["Exact match", "Edit similarity"]):
        for k, name in enumerate(LABELS):
            values = [results[name]["by_length"][b][key] for b in bins]
            ax.bar(x + (k - 0.5) * 0.4, values, width=0.38, color=COLORS[name], label=LABELS[name])
        ax.set_xticks(x, bins)
        ax.set_xlabel("Formula length (tokens)")
        ax.set_ylim(0, 1)
        style(ax, f"{title} by formula length ({split})")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, f"by_length_{split}.png")
    print("samples per bin:", {b: results["attention"]["by_length"][b]["n"] for b in bins})


def plot_examples(ds, pred, split, n=3):
    # Hình 4: n công thức Model 2 đoán đúng và n công thức đoán sai, chọn ngẫu nhiên (seed 0).
    pairs = list(zip(pred["reference"], pred["attention"]))
    groups = {"correct": [i for i, (r, p) in enumerate(pairs) if r == p],
              "wrong": [i for i, (r, p) in enumerate(pairs) if r != p]}
    rng = np.random.default_rng(0)
    picks = [(kind, int(i)) for kind, idx in groups.items() for i in rng.choice(idx, n, replace=False)]
    texts = []
    for _, i in picks:
        lines = [f"TRUE   : {pred['reference'][i]}", f"Model 2: {pred['attention'][i]}", f"Model 1: {pred['no_attention'][i]}"]
        texts.append("\n".join(textwrap.fill(line, 140, subsequent_indent=" " * 9) for line in lines))
    # Mỗi ví dụ 2 hàng: ảnh, rồi ô chữ cao theo số dòng (công thức dài xuống nhiều dòng hơn).
    heights = [h for text in texts for h in (2.0, 0.15 * (text.count("\n") + 1) + 0.3)]
    fig, axes = plt.subplots(len(heights), 1, figsize=(10, sum(heights)), gridspec_kw={"height_ratios": heights})
    for k, ((kind, i), text) in enumerate(zip(picks, texts)):
        image_ax, text_ax = axes[2 * k], axes[2 * k + 1]
        image_ax.imshow(ds[split][int(pred["index"][i])]["image"])
        image_ax.set_xticks([])
        image_ax.set_yticks([])
        image_ax.set_title(f"Model 2 {kind}", loc="left", fontsize=10)
        text_ax.axis("off")
        text_ax.text(0, 1, text.replace("$", r"\$"), va="top", fontsize=7, family="monospace", transform=text_ax.transAxes)
    save(fig, f"examples_{split}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    split = parser.parse_args().split

    FIGURES.mkdir(exist_ok=True)
    ds = load_data()
    id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
    plot_training()
    plot_attention(ds, id_to_token)

    eval_file = ARTIFACTS / f"eval_{split}.json"
    if not eval_file.exists():
        print(f"Skip figures 3-4: run `python -m task3_im2latex.evaluate --split {split}` first.")
        return
    results = json.loads(eval_file.read_text())
    for name in LABELS:
        r = results[name]
        print(f"{LABELS[name]:38s} exact match {r['exact_match']:.4f} | BLEU-4 {r['bleu4']:.4f} | "
              f"edit similarity {r['edit_similarity']:.4f}")
    plot_by_length(results, split)
    plot_examples(ds, json.loads((ARTIFACTS / f"predictions_{split}.json").read_text(encoding="utf-8")), split)


if __name__ == "__main__":
    main()
