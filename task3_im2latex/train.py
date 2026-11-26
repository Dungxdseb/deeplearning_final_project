"""Task 3: Image-to-LaTeX (im2latex-100k).

DenseNet encoder + LSTM/GRU decoder, so sánh có / không có attention.
Chạy trên máy (từ thư mục gốc):  python -m task3_im2latex.train
Chạy trên Kaggle: dán toàn bộ file này vào một ô notebook, bật GPU và Internet.
Đổi CELL bên dưới để chọn loại RNN của decoder; mỗi lượt chạy train 2 mô hình (có / không attention).
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers, ops
from datasets import load_dataset, load_from_disk

# Khi dán vào notebook Kaggle thì không có __file__: dùng thư mục làm việc (/kaggle/working).
TASK_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ARTIFACTS = TASK_DIR / "artifacts"
LOCAL_DATA = TASK_DIR.parent / "data" / "im2latex-100k"

IMG_H, IMG_W = 64, 320
MAX_TOKENS = 150              # công thức dài nhất trong train/val (xem eda.py)
SEQ_LEN = MAX_TOKENS + 2      # thêm <start> và <end>
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
PAD, START, END, UNK = range(4)
EMB = 256                     # kích thước embedding của token
UNITS = 512                   # số chiều của đặc trưng ảnh và của RNN
CELL = "gru"                  # loại RNN của decoder: "lstm" hoặc "gru" (bản LSTM đã train trước đó)
BATCH_SIZE = 64
EPOCHS = 20
SANITY_N = 128                # số mẫu cho bước kiểm tra "học thuộc"
SANITY_EPOCHS = 300           # DenseNet học thuộc chậm hơn CNN thường nên cần nhiều epoch hơn


def load_data():
    # Trên máy: đọc data/ đã tải sẵn. Trên Kaggle: tải từ Hugging Face (cần bật Internet).
    if LOCAL_DATA.exists():
        return load_from_disk(str(LOCAL_DATA))
    return load_dataset("yuntian-deng/im2latex-100k")


def build_vocab(formulas):
    # Từ điển xây từ tập train, sắp theo tần suất giảm dần.
    counts = Counter(t for f in formulas for t in f.split())
    return SPECIALS + sorted(counts, key=lambda t: (-counts[t], t))


def encode(formula, token_to_id):
    seq = [START] + [token_to_id.get(t, UNK) for t in formula.split()] + [END]
    return seq + [PAD] * (SEQ_LEN - len(seq))


def strip_ids(ids):
    # Bỏ <start> ở đầu (nếu có) và cắt tại <end> đầu tiên.
    ids = [int(i) for i in ids if i != START]
    return ids[:ids.index(END)] if END in ids else ids


def decode_ids(ids, id_to_token):
    return " ".join(id_to_token[i] for i in strip_ids(ids))


def to_gray_array(data):
    # Ảnh RGB 320x64 -> ảnh xám uint8 (N, 64, 320, 1). Việc chia 255 nằm trong mô hình.
    out = np.empty((len(data), IMG_H, IMG_W, 1), dtype="uint8")
    for start in range(0, len(data), 1000):
        images = data[start:start + 1000]["image"]
        out[start:start + len(images), :, :, 0] = np.stack([np.asarray(im.convert("L")) for im in images])
    return out


class PositionEmbedding(layers.Layer):
    # Cộng một vector học được cho mỗi ô trong lưới 8x40 để decoder biết vị trí của đặc trưng.
    def build(self, input_shape):
        self.pos = self.add_weight(shape=tuple(input_shape[1:]), initializer="random_normal", name="pos")

    def call(self, x):
        return x + self.pos


def batch_norm():
    # momentum=0.9 (mặc định 0.99): thống kê dùng khi dự đoán cập nhật kịp theo trọng số.
    # Với 0.99, mô hình train tốt nhưng khi tự sinh chuỗi lại không "nhìn" thấy ảnh.
    return layers.BatchNormalization(momentum=0.9)


def dense_block(x, n_layers, growth):
    # Mỗi lớp nhận đặc trưng của tất cả các lớp trước (nối theo kênh), nhờ đó giữ được
    # chi tiết nhỏ (chỉ số trên/dưới) từ các lớp nông. Lớp 1x1 (bottleneck) giảm tính toán.
    for _ in range(n_layers):
        y = layers.ReLU()(batch_norm()(x))
        y = layers.Conv2D(4 * growth, 1, use_bias=False)(y)
        y = layers.ReLU()(batch_norm()(y))
        y = layers.Conv2D(growth, 3, padding="same", use_bias=False)(y)
        x = layers.Concatenate()([x, y])
    return x


def build_models(use_attention, vocab_size, cell="lstm"):
    # Encoder: DenseNet theo poster Stanford (Zheng, Zhou, Hu): 4 khối, growth 16/32/32/32,
    # giữa các khối chỉ BN + max pooling. Ảnh thu nhỏ 8 lần (64x320 -> 8x40),
    # 64 + 4*(16+32+32+32) = 512 kênh -> 320 vector, mỗi vector 512 chiều.
    image = keras.Input((IMG_H, IMG_W, 1), name="image")
    x = layers.Rescaling(1 / 255)(image)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.MaxPooling2D(2)(layers.ReLU()(batch_norm()(x)))                 # 32x160
    for growth, pool in [(16, (2, 2)), (32, (2, 1)), (32, (1, 2)), (32, None)]:  # 16x80, 8x80, 8x40, 8x40
        x = batch_norm()(dense_block(x, 4, growth))
        if pool:
            x = layers.MaxPooling2D(pool)(x)
    x = layers.Reshape((-1, 512))(x)
    features = PositionEmbedding()(layers.Dense(UNITS)(x))
    pooled = layers.GlobalAveragePooling1D()(features)
    # Trạng thái đầu của RNN lấy từ ảnh: LSTM cần h0 và c0, GRU chỉ cần h0.
    init_states = [layers.Dense(UNITS, activation="tanh")(pooled)]
    if cell == "lstm":
        init_states.append(layers.Dense(UNITS, activation="tanh")(pooled))
    encoder = keras.Model(image, [features] + init_states, name="encoder")

    # Decoder: LSTM hoặc GRU, mỗi bước nhìn lại các vector ảnh qua attention (nếu có).
    embed = layers.Embedding(vocab_size, EMB)
    rnn = (layers.GRU if cell == "gru" else layers.LSTM)(UNITS, return_sequences=True, return_state=True)
    # Attention kiểu Luong (tích vô hướng). Không dùng AdditiveAttention vì nó tạo
    # mảng batch x 151 x 320 x 512 (khoảng 6 GB với batch 64), dễ hết bộ nhớ GPU.
    attention = layers.Attention(use_scale=True)
    combine = layers.Dense(UNITS, activation="tanh")
    classifier = layers.Dense(vocab_size)

    def decode(tokens, feats, states):
        out, *states = rnn(embed(tokens), initial_state=states)
        scores = None
        if use_attention:
            context, scores = attention([out, feats], return_attention_scores=True)
            out = layers.Concatenate()([out, context])
        return classifier(combine(out)), states, scores

    # Mô hình để train (teacher forcing): đưa cả chuỗi đúng vào cùng lúc.
    tokens = keras.Input((SEQ_LEN - 1,), dtype="int32", name="dec_in")
    logits, _, _ = decode(tokens, features, init_states)
    # Mô hình LSTM giữ tên cũ (attention / no_attention) để dùng tiếp trọng số đã train; GRU thêm tiền tố gru_.
    name = ("gru_" if cell == "gru" else "") + ("attention" if use_attention else "no_attention")
    model = keras.Model([image, tokens], logits, name=name)

    # Mô hình 1 bước để sinh chuỗi: mỗi lần đoán 1 token, dùng chung trọng số với mô hình train.
    step_token = keras.Input((1,), dtype="int32")
    step_feats = keras.Input(tuple(features.shape[1:]))
    step_states = [keras.Input((UNITS,)) for _ in init_states]
    step_logits, new_states, step_scores = decode(step_token, step_feats, step_states)
    if use_attention:
        # Trả thêm điểm attention trên 320 ô ảnh (để vẽ attention map).
        decoder_step = keras.Model([step_token, step_feats] + step_states, [step_logits] + new_states + [step_scores])
    else:
        # Mô hình không attention chỉ thấy ảnh qua trạng thái đầu nên không nhận feats.
        decoder_step = keras.Model([step_token] + step_states, [step_logits] + new_states)
    return model, encoder, decoder_step


def masked_accuracy(y_true, y_pred):
    # Độ chính xác từng token, bỏ qua <pad>.
    y_true = ops.cast(y_true, "int32")
    mask = ops.cast(ops.not_equal(y_true, PAD), "float32")
    correct = ops.cast(ops.equal(ops.cast(ops.argmax(y_pred, axis=-1), "int32"), y_true), "float32")
    return ops.sum(correct * mask) / ops.sum(mask)


def compile_model(model):
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=PAD),
        metrics=[masked_accuracy],
    )


def greedy_decode(encoder, decoder_step, images, id_to_token, batch_size=256):
    # Sinh chuỗi: mỗi bước chọn token có xác suất cao nhất, dừng khi mọi mẫu đã ra <end>.
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])   # LSTM: [h, c], GRU: [h]
        use_feats = len(decoder_step.inputs) == 2 + len(states)   # chỉ mô hình attention nhận feats
        token = np.full((len(feats), 1), START, dtype="int32")
        done = np.zeros(len(feats), dtype=bool)
        steps = []
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token] + ([feats] if use_feats else []) + states)
            logits, states = outputs[0], list(outputs[1:1 + len(states)])   # bỏ điểm attention (nếu có)
            token = logits[:, -1].argmax(axis=-1).astype("int32")[:, None]
            steps.append(token[:, 0])
            done |= token[:, 0] == END
            if done.all():
                break
        results += [decode_ids(row, id_to_token) for row in np.stack(steps, axis=1)]
    return results


def beam_search_decode(encoder, decoder_step, images, id_to_token, beam_size=5, batch_size=64):
    # Beam search: mỗi bước giữ beam_size chuỗi có tổng log-xác suất cao nhất (greedy chỉ giữ 1).
    # Cuối cùng chọn chuỗi có log-xác suất trung bình mỗi token cao nhất, để không thiên vị chuỗi ngắn.
    # beam_size=1 cho kết quả giống hệt greedy_decode.
    k = beam_size
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        b = len(feats)
        use_feats = len(decoder_step.inputs) == 2 + len(states)
        feats = np.repeat(feats, k, axis=0)                       # mỗi ảnh k beam, nằm ở hàng i*k ... i*k+k-1
        states = [np.repeat(s, k, axis=0) for s in states]
        token = np.full((b * k, 1), START, dtype="int32")
        scores = np.tile([0.0] + [-np.inf] * (k - 1), b)          # lúc đầu chỉ 1 beam, tránh sinh k chuỗi trùng nhau
        finished = np.zeros(b * k, dtype=bool)
        lengths = np.zeros(b * k)
        history = np.zeros((b * k, 0), dtype="int32")
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token] + ([feats] if use_feats else []) + states)
            logits = outputs[0][:, -1].astype("float64")
            logits -= logits.max(axis=-1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))   # log-softmax
            logp[finished] = -np.inf                              # beam đã ra <end>: chỉ lặp lại <end>, điểm giữ nguyên
            logp[finished, END] = 0.0
            vocab = logp.shape[1]
            total = (scores[:, None] + logp).reshape(b, k * vocab)
            best = np.argsort(-total, axis=1)[:, :k]              # k ứng viên tốt nhất của mỗi ảnh
            parent = (best // vocab + np.arange(b)[:, None] * k).ravel()
            new_token = (best % vocab).ravel()
            scores = np.take_along_axis(total, best, axis=1).ravel()
            history = np.concatenate([history[parent], new_token[:, None]], axis=1)
            lengths = lengths[parent] + ~finished[parent]          # đếm token đến hết <end>
            finished = finished[parent] | (new_token == END)
            states = [s[parent] for s in outputs[1:1 + len(states)]]
            token = new_token[:, None].astype("int32")
            if finished.all():
                break
        best_beam = (scores / lengths).reshape(b, k).argmax(axis=1) + np.arange(b) * k
        results += [decode_ids(history[i], id_to_token) for i in best_beam]
    return results


def plot_histories(histories, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, h in histories.items():
        color = "#eb6834" if name.endswith("no_attention") else "#2a78d6"
        ax.plot(h["loss"], color=color, linewidth=2, label=f"{name} - train")
        ax.plot(h["val_loss"], color=color, linewidth=2, linestyle="--", label=f"{name} - val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss", loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    keras.utils.set_random_seed(42)
    print("TensorFlow", tf.__version__, "| Keras", keras.__version__)
    print("GPU:", tf.config.list_physical_devices("GPU"))
    print("Decoder RNN:", CELL)
    ARTIFACTS.mkdir(exist_ok=True)

    # Bước 2: tiền xử lý.
    ds = load_data()
    formulas = {split: ds[split]["formula"] for split in ["train", "val"]}
    assert max(len(f.split()) for split in formulas for f in formulas[split]) <= MAX_TOKENS
    id_to_token = build_vocab(formulas["train"])
    token_to_id = {t: i for i, t in enumerate(id_to_token)}
    (ARTIFACTS / "vocab.json").write_text(json.dumps(id_to_token, ensure_ascii=False), encoding="utf-8")
    print("Vocabulary size (incl. special tokens):", len(id_to_token))

    Y = {split: np.array([encode(f, token_to_id) for f in formulas[split]], dtype="int32") for split in formulas}
    dec_in = {split: Y[split][:, :-1] for split in Y}   # <start> x1 ... xn
    dec_out = {split: Y[split][:, 1:] for split in Y}   # x1 ... xn <end>
    targets = {split: [" ".join(f.split()) for f in formulas[split]] for split in formulas}
    # Kiểm tra: mã hoá rồi giải mã phải ra lại đúng công thức gốc.
    assert all(decode_ids(y, id_to_token) == t for y, t in zip(Y["train"], targets["train"]))
    print("Round-trip OK on all", len(Y["train"]), "train formulas")
    X = {split: to_gray_array(ds[split]) for split in formulas}
    print("X train:", X["train"].shape, "| X val:", X["val"].shape)

    # Bước 3: kiểm tra kích thước trên 1 batch (chưa train).
    for use_attention in [True, False]:
        model, _, _ = build_models(use_attention, len(id_to_token), CELL)
        logits = model.predict_on_batch([X["train"][:64], dec_in["train"][:64]])
        print(model.name, "| params:", f"{model.count_params():,}", "| output:", logits.shape)
        assert logits.shape == (64, SEQ_LEN - 1, len(id_to_token))

    # Bước 4a: kiểm tra code trước khi train thật bằng cách cho mô hình học thuộc SANITY_N mẫu.
    # Nếu code đúng, loss về gần 0 và mô hình đoán lại đúng gần hết các mẫu này.
    model, encoder, decoder_step = build_models(True, len(id_to_token), CELL)
    compile_model(model)
    n = SANITY_N
    history = model.fit([X["train"][:n], dec_in["train"][:n]], dec_out["train"][:n],
                        batch_size=32, epochs=SANITY_EPOCHS, verbose=0)
    preds = greedy_decode(encoder, decoder_step, X["train"][:n], id_to_token)
    n_match = sum(p == t for p, t in zip(preds, targets["train"][:n]))
    print(f"SANITY CHECK: final loss {history.history['loss'][-1]:.4f}, "
          f"exact match {n_match}/{len(preds)} memorized samples")

    # Bước 4b: train thật 2 mô hình: có attention và không có attention.
    histories = {}
    for use_attention in [True, False]:
        model, encoder, decoder_step = build_models(use_attention, len(id_to_token), CELL)
        compile_model(model)
        callbacks = [
            keras.callbacks.ModelCheckpoint(str(ARTIFACTS / f"{model.name}.weights.h5"),
                                            save_best_only=True, save_weights_only=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=1, min_lr=1e-5),
            keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
        ]
        history = model.fit(
            [X["train"], dec_in["train"]], dec_out["train"],
            validation_data=([X["val"], dec_in["val"]], dec_out["val"]),
            batch_size=BATCH_SIZE, epochs=EPOCHS, callbacks=callbacks, verbose=2,
        )
        histories[model.name] = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        (ARTIFACTS / f"history_{model.name}.json").write_text(json.dumps(histories[model.name]), encoding="utf-8")

        # Xem nhanh 5 mẫu val.
        for p, t in zip(greedy_decode(encoder, decoder_step, X["val"][:5], id_to_token), targets["val"][:5]):
            print("TRUE:", t)
            print("PRED:", p, "\n")

    plot_histories(histories, ARTIFACTS / f"loss_curves_{CELL}.png")
    print("Saved to", ARTIFACTS)


if __name__ == "__main__":
    main()
