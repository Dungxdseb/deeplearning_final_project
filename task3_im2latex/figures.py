# Task 3 (im2latex-100k): vẽ hình cho báo cáo, lưu PNG vào artifacts/figures/.
# Chạy từ thư mục gốc: python task3_im2latex/figures.py
# Hình 1-2 (đường loss, attention map) chỉ cần artifacts từ Kaggle.
# Hình 3-4 (kết quả theo độ dài, ví dụ đúng/sai) đọc kết quả test (greedy) đã lưu, không chạy lại test.
import json
import textwrap

import matplotlib
matplotlib.use("Agg")   # chỉ lưu file, không mở cửa sổ
import matplotlib.pyplot as plt
import numpy as np

from model import ARTIFACTS, END, START, build_models, load_data

FIGURES = ARTIFACTS / "figures"
LABELS = {"no_attention": "Model 1: DenseNet + LSTM", "gru_no_attention": "Model 1: DenseNet + GRU",
          "attention": "Model 2: DenseNet + LSTM + attention", "gru_attention": "Model 2: DenseNet + GRU + attention"}
SHORT = {"attention": "M2 LSTM", "gru_attention": "M2 GRU", "no_attention": "M1 LSTM", "gru_no_attention": "M1 GRU"}
# màu theo có / không attention; bản GRU vẽ cột gạch chéo
COLORS = {"attention": "#2a78d6", "no_attention": "#eb6834", "gru_attention": "#2a78d6", "gru_no_attention": "#eb6834"}


def style(ax, title):
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


FIGURES.mkdir(exist_ok=True)
ds = load_data()
id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))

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
        style(ax, f"{title} - {cell} decoder")
    axes[row, 0].legend(frameon=False, fontsize=8)
axes[1, 0].set_xlabel("Epoch")
axes[1, 1].set_xlabel("Epoch")
save(fig, "training_curves.png")

# Hình 2: chỗ Model 2 "nhìn" trên ảnh khi sinh 12 token đầu (1 ảnh của tập val), cho bản LSTM và bản GRU.
example = ds["val"][2]
image = np.asarray(example["image"].convert("L"))[:, :, None]
print("attention example TRUE:", " ".join(example["formula"].split()))
for cell, name in [("lstm", "attention"), ("gru", "gru_attention")]:
    model, encoder, decoder_step = build_models(cell, True, len(id_to_token))
    model.load_weights(str(ARTIFACTS / f"{name}.weights.h5"))
    # sinh từng token (greedy), giữ lại điểm attention trên lưới 8x40 của từng bước
    feats, *states = encoder.predict_on_batch(image[None])     # LSTM: [h, c], GRU: [h]
    token = np.array([[START]], dtype="int32")
    tokens, maps = [], []
    while len(tokens) < 12:
        logits, *states, scores = decoder_step.predict_on_batch([token, feats] + states)
        token = logits[:, -1].argmax(axis=-1).astype("int32")[:, None]
        if token[0, 0] == END:
            break
        tokens.append(id_to_token[token[0, 0]])
        maps.append(scores[0, 0].reshape(8, 40))
    print(f"{name} PRED (first 12 tokens):", " ".join(tokens))

    rows = (len(tokens) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 1.4 * rows))
    for step, (ax, tok, att) in enumerate(zip(axes.flat, tokens, maps), 1):
        ax.imshow(image[:, :, 0], cmap="gray")
        ax.imshow(np.kron(att, np.ones((8, 8))), cmap="Oranges", alpha=0.6)   # phóng lưới 8x40 lên 64x320
        ax.set_title(f"step {step}: {tok}".replace("$", r"\$"), loc="left", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(tokens):]:
        ax.axis("off")
    save(fig, f"attention_map_{cell}.png")

# Hình 3-4: kết quả test (greedy) do evaluate.py đã lưu
results = json.loads((ARTIFACTS / "eval_test.json").read_text())
pred = json.loads((ARTIFACTS / "predictions_test.json").read_text(encoding="utf-8"))
for name in LABELS:
    r = results[name]
    print(f"{LABELS[name]:38s} exact match {r['exact_match']:.4f} | BLEU-4 {r['bleu4']:.4f} | "
          f"edit similarity {r['edit_similarity']:.4f}")

# Hình 3: exact match và edit similarity theo độ dài công thức, 4 mô hình.
bins = list(results["attention"]["by_length"])
print("samples per bin:", {b: results["attention"]["by_length"][b]["n"] for b in bins})
x = np.arange(len(bins))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, key, title in zip(axes, ["exact_match", "edit_similarity"], ["Exact match", "Edit similarity"]):
    for k, name in enumerate(LABELS):
        values = [results[name]["by_length"][b][key] for b in bins]
        ax.bar(x + (k - 1.5) * 0.2, values, width=0.18, color=COLORS[name], label=LABELS[name],
               hatch="///" if name.startswith("gru_") else None, hatchcolor="white", linewidth=0)
    ax.set_xticks(x, bins)
    ax.set_xlabel("Formula length (tokens)")
    ax.set_ylim(0, 1)
    style(ax, f"{title} by formula length (test)")
axes[0].legend(frameon=False, fontsize=8)
save(fig, "by_length_test.png")

# Hình 4: 3 công thức Model 2 (LSTM) đoán đúng và 3 công thức đoán sai, chọn ngẫu nhiên (seed 0),
# kèm dự đoán của cả 4 mô hình.
correct = [i for i, (r, p) in enumerate(zip(pred["reference"], pred["attention"])) if r == p]
wrong = [i for i, (r, p) in enumerate(zip(pred["reference"], pred["attention"])) if r != p]
rng = np.random.default_rng(0)
picks = [("correct", int(i)) for i in rng.choice(correct, 3, replace=False)]
picks += [("wrong", int(i)) for i in rng.choice(wrong, 3, replace=False)]
texts = []
for _, i in picks:
    lines = [f"{'TRUE':7s}: {pred['reference'][i]}"]
    lines += [f"{SHORT[name]:7s}: {pred[name][i]}" for name in ["attention", "gru_attention", "no_attention", "gru_no_attention"]]
    texts.append("\n".join(textwrap.fill(line, 140, subsequent_indent=" " * 9) for line in lines))
# mỗi ví dụ 2 hàng: ảnh, rồi ô chữ cao theo số dòng (công thức dài xuống nhiều dòng hơn)
heights = [h for text in texts for h in (2.0, 0.17 * (text.count("\n") + 1) + 0.5)]
fig, axes = plt.subplots(len(heights), 1, figsize=(10, sum(heights)), gridspec_kw={"height_ratios": heights})
for k, ((kind, i), text) in enumerate(zip(picks, texts)):
    image_ax, text_ax = axes[2 * k], axes[2 * k + 1]
    image_ax.imshow(ds["test"][int(pred["index"][i])]["image"])
    image_ax.set_xticks([])
    image_ax.set_yticks([])
    image_ax.set_title(f"Model 2 (LSTM) {kind}", loc="left", fontsize=10)
    text_ax.axis("off")
    text_ax.text(0, 1, text.replace("$", r"\$"), va="top", fontsize=7, family="monospace", transform=text_ax.transAxes)
save(fig, "examples_test.png")
