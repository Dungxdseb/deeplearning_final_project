# Task 3: vẽ hình cho báo cáo, lưu vào artifacts/figures/
import json

import matplotlib.pyplot as plt
import numpy as np

from model import ARTIFACTS, START, END, load_data, build_models

FIGURES = ARTIFACTS / "figures"
LABELS = {"no_attention": "Model 1: DenseNet + LSTM", "gru_no_attention": "Model 1: DenseNet + GRU",
          "attention": "Model 2: DenseNet + LSTM + attention", "gru_attention": "Model 2: DenseNet + GRU + attention"}
COLORS = {"attention": "#2a78d6", "no_attention": "#eb6834", "gru_attention": "#2a78d6", "gru_no_attention": "#eb6834"}


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", FIGURES / name)


FIGURES.mkdir(exist_ok=True)
ds = load_data()
id_to_token = json.loads((ARTIFACTS / "vocab.json").read_text(encoding="utf-8"))

# Hình 1: loss và độ chính xác từng token qua các epoch, hàng trên LSTM, hàng dưới GRU.
# Nét liền: train, nét đứt: val, chấm tròn: epoch có val_loss thấp nhất (trọng số được giữ lại).
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey="col")
for row, cell in enumerate(["LSTM", "GRU"]):
    names = ["no_attention", "attention"] if cell == "LSTM" else ["gru_no_attention", "gru_attention"]
    for col, key in enumerate(["loss", "masked_accuracy"]):
        ax = axes[row, col]
        for name in names:
            h = json.loads((ARTIFACTS / f"history_{name}.json").read_text())
            epochs = range(1, len(h[key]) + 1)
            best = int(np.argmin(h["val_loss"]))
            ax.plot(epochs, h[key], color=COLORS[name], linewidth=2, label=f"{LABELS[name]} - train")
            ax.plot(epochs, h["val_" + key], color=COLORS[name], linewidth=2, linestyle="--", label=f"{LABELS[name]} - val")
            ax.plot(best + 1, h["val_" + key][best], "o", color=COLORS[name], markersize=8)
        title = "Loss" if key == "loss" else "Token accuracy (teacher forcing)"
        ax.set_title(f"{title} - {cell} decoder", loc="left")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[row, 0].legend(frameon=False, fontsize=8)
axes[1, 0].set_xlabel("Epoch")
axes[1, 1].set_xlabel("Epoch")
save(fig, "training_curves.png")

# Hình 2: chỗ Model 2 "nhìn" trên ảnh khi sinh 12 token đầu của 1 ảnh tập val, bản LSTM và bản GRU
example = ds["val"][2]
image = np.asarray(example["image"].convert("L"))[:, :, None]
print("TRUE:", " ".join(example["formula"].split()))
for cell, name in [("lstm", "attention"), ("gru", "gru_attention")]:
    model, encoder, decoder_step = build_models(cell, True, len(id_to_token))
    model.load_weights(str(ARTIFACTS / f"{name}.weights.h5"))
    feats, *states = encoder.predict_on_batch(image[None])
    token = np.array([[START]], dtype="int32")
    tokens = []
    maps = []
    while len(tokens) < 12:
        outputs = decoder_step.predict_on_batch([token, feats] + states)
        logits, states, scores = outputs[0], outputs[1:-1], outputs[-1]
        next_id = int(logits[0, 0].argmax())
        if next_id == END:
            break
        tokens.append(id_to_token[next_id])
        maps.append(scores[0, 0].reshape(8, 40))     # điểm attention trên lưới 8x40
        token = np.array([[next_id]], dtype="int32")
    print(name, "PRED:", " ".join(tokens))

    rows = (len(tokens) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 1.4 * rows))
    for step, (ax, tok, att) in enumerate(zip(axes.flat, tokens, maps), 1):
        ax.imshow(image[:, :, 0], cmap="gray")
        ax.imshow(np.kron(att, np.ones((8, 8))), cmap="Oranges", alpha=0.6)   # phóng lưới 8x40 lên 64x320
        ax.set_title(f"step {step}: {tok}", loc="left", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    save(fig, f"attention_map_{cell}.png")
