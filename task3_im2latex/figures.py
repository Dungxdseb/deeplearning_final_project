"""Task 3: vẽ hình cho báo cáo, lưu PNG vào task3_im2latex/artifacts/figures/.

Chạy từ thư mục gốc:
  python -m task3_im2latex.figures --split val    # trước khi chốt mô hình
  python -m task3_im2latex.figures --split test   # bản cuối, sau khi đã chạy evaluate --split test
  python -m task3_im2latex.figures --split test --beam 5   # hình 3-4 cho kết quả beam search
Hình 1-2 (đường loss, attention map) chỉ cần artifacts từ Kaggle.
Hình 3-4 (kết quả theo độ dài, ví dụ đúng/sai) cần chạy evaluate với cùng --split và --beam trước.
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
LABELS = {"no_attention": "Model 1: DenseNet + LSTM", "gru_no_attention": "Model 1: DenseNet + GRU",
          "attention": "Model 2: DenseNet + LSTM + attention", "gru_attention": "Model 2: DenseNet + GRU + attention"}
SHORT = {"attention": "M2 LSTM", "gru_attention": "M2 GRU", "no_attention": "M1 LSTM", "gru_no_attention": "M1 GRU"}
COLORS = {"attention": "#2a78d6", "no_attention": "#eb6834"}   # màu theo có / không attention; GRU: cột gạch chéo


def color(name):
    return COLORS[name.removeprefix("gru_")]


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


def plot_training():
    # Hình 1: loss và độ chính xác từng token qua các epoch, hàng trên decoder LSTM, hàng dưới GRU.
    # Nét liền: train, nét đứt: val. Chấm tròn: epoch có val_loss thấp nhất, trọng số của epoch này được dùng để đánh giá.
    histories = {name: json.loads((ARTIFACTS / f"history_{name}.json").read_text()) for name in LABELS}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey="col")
    for row, cell in zip(axes, ["LSTM", "GRU"]):
        names = [name for name in LABELS if name.startswith("gru_") == (cell == "GRU")]
        for ax, key, title in zip(row, ["loss", "masked_accuracy"], ["Loss", "Token accuracy (teacher forcing)"]):
            for name in names:
                h = histories[name]
                epochs = range(1, len(h[key]) + 1)
                best = int(np.argmin(h["val_loss"]))
                ax.plot(epochs, h[key], color=color(name), linewidth=2, label=f"{LABELS[name]} - train")
                ax.plot(epochs, h[f"val_{key}"], color=color(name), linewidth=2, linestyle="--", label=f"{LABELS[name]} - val")
                ax.plot(best + 1, h[f"val_{key}"][best], "o", color=color(name), markersize=8)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            style(ax, f"{title} - {cell} decoder")
        row[0].legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    save(fig, "training_curves.png")


def attend(encoder, decoder_step, image, id_to_token, max_steps=40):
    # Sinh từng token cho 1 ảnh, giữ lại điểm attention (lưới 8x40) của từng bước.
    # states: [h, c] với LSTM, [h] với GRU.
    feats, *states = encoder.predict_on_batch(image[None])
    token, tokens, maps = np.array([[START]], dtype="int32"), [], []
    for _ in range(max_steps):
        logits, *states, scores = decoder_step.predict_on_batch([token, feats] + states)
        token = logits[:, -1].argmax(axis=-1).astype("int32")[:, None]
        if token[0, 0] == END:
            break
        tokens.append(id_to_token[token[0, 0]])
        maps.append(scores[0, 0].reshape(8, 40))
    return tokens, maps


def plot_attention(ds, id_to_token, cell, idx=2, n_steps=12):
    # Hình 2: chỗ Model 2 (decoder LSTM hoặc GRU) "nhìn" trên ảnh khi sinh từng token (ảnh lấy từ tập val).
    name = "gru_attention" if cell == "gru" else "attention"
    model, encoder, decoder_step = build_models(True, len(id_to_token), cell)
    model.load_weights(str(ARTIFACTS / f"{name}.weights.h5"))
    example = ds["val"][idx]
    image = np.asarray(example["image"].convert("L"))[:, :, None]
    tokens, maps = attend(encoder, decoder_step, image, id_to_token)
    print(f"{name} example TRUE:", " ".join(example["formula"].split()))
    print(f"{name} example PRED:", " ".join(tokens))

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
    save(fig, f"attention_map_{cell}.png")


def plot_by_length(results, tag):
    # Hình 3: exact match và edit similarity theo độ dài công thức, 4 mô hình.
    bins = list(results["attention"]["by_length"])
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ["exact_match", "edit_similarity"], ["Exact match", "Edit similarity"]):
        for k, name in enumerate(LABELS):
            values = [results[name]["by_length"][b][key] for b in bins]
            ax.bar(x + (k - 1.5) * 0.2, values, width=0.18, color=color(name), label=LABELS[name],
                   hatch="///" if name.startswith("gru_") else None, hatchcolor="white", linewidth=0)
        ax.set_xticks(x, bins)
        ax.set_xlabel("Formula length (tokens)")
        ax.set_ylim(0, 1)
        style(ax, f"{title} by formula length ({tag})")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, f"by_length_{tag}.png")
    print("samples per bin:", {b: results["attention"]["by_length"][b]["n"] for b in bins})


def plot_examples(ds, pred, split, tag, n=3):
    # Hình 4: n công thức Model 2 (LSTM) đoán đúng và n công thức đoán sai, chọn ngẫu nhiên (seed 0),
    # kèm dự đoán của cả 4 mô hình.
    pairs = list(zip(pred["reference"], pred["attention"]))
    groups = {"correct": [i for i, (r, p) in enumerate(pairs) if r == p],
              "wrong": [i for i, (r, p) in enumerate(pairs) if r != p]}
    rng = np.random.default_rng(0)
    picks = [(kind, int(i)) for kind, idx in groups.items() for i in rng.choice(idx, n, replace=False)]
    texts = []
    for _, i in picks:
        lines = [f"{'TRUE':7s}: {pred['reference'][i]}"]
        lines += [f"{SHORT[name]:7s}: {pred[name][i]}" for name in ["attention", "gru_attention", "no_attention", "gru_no_attention"]]
        texts.append("\n".join(textwrap.fill(line, 140, subsequent_indent=" " * 9) for line in lines))
    # Mỗi ví dụ 2 hàng: ảnh, rồi ô chữ cao theo số dòng (công thức dài xuống nhiều dòng hơn).
    heights = [h for text in texts for h in (2.0, 0.17 * (text.count("\n") + 1) + 0.5)]
    fig, axes = plt.subplots(len(heights), 1, figsize=(10, sum(heights)), gridspec_kw={"height_ratios": heights})
    for k, ((kind, i), text) in enumerate(zip(picks, texts)):
        image_ax, text_ax = axes[2 * k], axes[2 * k + 1]
        image_ax.imshow(ds[split][int(pred["index"][i])]["image"])
        image_ax.set_xticks([])
        image_ax.set_yticks([])
        image_ax.set_title(f"Model 2 (LSTM) {kind}", loc="left", fontsize=10)
        text_ax.axis("off")
        text_ax.text(0, 1, text.replace("$", r"\$"), va="top", fontsize=7, family="monospace", transform=text_ax.transAxes)
    save(fig, f"examples_{tag}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--beam", type=int, default=1, help="hình 3-4 cho kết quả của evaluate --beam này (1 = greedy)")
    args = parser.parse_args()
    split = args.split
    tag = split if args.beam == 1 else f"{split}_beam{args.beam}"   # giống tên file của evaluate.py

    FIGURES.mkdir(exist_ok=True)
    ds = load_data()
    id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))
    plot_training()
    for cell in ["lstm", "gru"]:
        plot_attention(ds, id_to_token, cell)

    eval_file = ARTIFACTS / f"eval_{tag}.json"
    if not eval_file.exists():
        print(f"Skip figures 3-4: run `python -m task3_im2latex.evaluate --split {split} --beam {args.beam}` first.")
        return
    results = json.loads(eval_file.read_text())
    for name in LABELS:
        r = results[name]
        print(f"{LABELS[name]:38s} exact match {r['exact_match']:.4f} | BLEU-4 {r['bleu4']:.4f} | "
              f"edit similarity {r['edit_similarity']:.4f}")
    plot_by_length(results, tag)
    plot_examples(ds, json.loads((ARTIFACTS / f"predictions_{tag}.json").read_text(encoding="utf-8")), split, tag)


if __name__ == "__main__":
    main()
