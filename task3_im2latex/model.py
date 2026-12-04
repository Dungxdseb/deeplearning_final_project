# Task 3 (im2latex-100k): các hàm dùng chung cho train.py, evaluate.py, figures.py, eda.py
# Encoder DenseNet + decoder LSTM/GRU, có hoặc không có attention; sinh chuỗi bằng greedy hoặc beam search.
from pathlib import Path

import numpy as np
from datasets import load_dataset, load_from_disk
from tensorflow.keras.layers import (Attention, BatchNormalization, Concatenate, Conv2D, Dense, Embedding,
                                     GlobalAveragePooling1D, GRU, Input, Layer, LSTM, MaxPooling2D, ReLU,
                                     Rescaling, Reshape)
from tensorflow.keras.models import Model

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"    # trọng số, từ điển, kết quả, hình
LOCAL_DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"

IMG_H, IMG_W = 64, 320
MAX_TOKENS = 150              # công thức dài nhất trong train/val (xem eda.py)
SEQ_LEN = MAX_TOKENS + 2      # thêm <start> và <end>
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
PAD, START, END, UNK = range(4)
EMB = 256                     # kích thước embedding của token
UNITS = 512                   # số chiều của đặc trưng ảnh và của RNN


def load_data():
    # Trên máy: đọc data/ đã tải sẵn (get_latex_dataset.py). Trên Kaggle: tải từ Hugging Face (cần bật Internet).
    if LOCAL_DATA.exists():
        return load_from_disk(str(LOCAL_DATA))
    return load_dataset("yuntian-deng/im2latex-100k")


def to_gray_array(data):
    # Ảnh RGB 320x64 -> mảng ảnh xám uint8 (N, 64, 320, 1). Việc chia 255 nằm trong mô hình.
    X = np.empty((len(data), IMG_H, IMG_W, 1), dtype="uint8")
    for start in range(0, len(data), 1000):
        images = data[start:start + 1000]["image"]
        X[start:start + len(images), :, :, 0] = np.stack([np.asarray(im.convert("L")) for im in images])
    return X


def decode_ids(ids, id_to_token):
    # Dãy số -> công thức: bỏ <start>, cắt tại <end> đầu tiên.
    ids = [int(i) for i in ids if i != START]
    if END in ids:
        ids = ids[:ids.index(END)]
    return " ".join(id_to_token[i] for i in ids)


class PositionEmbedding(Layer):
    # Cộng một vector học được cho mỗi ô trong lưới 8x40, để decoder biết đặc trưng nằm ở đâu trên ảnh.
    def build(self, input_shape):
        self.pos = self.add_weight(shape=tuple(input_shape[1:]), initializer="random_normal", name="pos")

    def call(self, x):
        return x + self.pos


def dense_block(x, n_layers, growth):
    # Khối dense: mỗi lớp nhận đặc trưng của mọi lớp trước (nối theo kênh), nên giữ được chi tiết nhỏ
    # như chỉ số trên/dưới. Lớp 1x1 giảm số kênh trước lớp 3x3 cho đỡ tính toán.
    # BatchNormalization dùng momentum 0.9: với mặc định 0.99, mô hình bỏ qua ảnh khi tự sinh chuỗi.
    for _ in range(n_layers):
        y = ReLU()(BatchNormalization(momentum=0.9)(x))
        y = Conv2D(4 * growth, 1, use_bias=False)(y)
        y = ReLU()(BatchNormalization(momentum=0.9)(y))
        y = Conv2D(growth, 3, padding="same", use_bias=False)(y)
        x = Concatenate()([x, y])
    return x


def build_models(cell, use_attention, vocab_size):
    # Trả về 3 mô hình dùng chung các lớp (chung trọng số):
    #   model: để train (teacher forcing); encoder: ảnh -> đặc trưng; decoder_step: sinh 1 token mỗi lần.

    # Encoder DenseNet (theo poster Stanford của Zheng, Zhou, Hu): 4 khối dense, growth 16/32/32/32,
    # giữa các khối chỉ có BN + max pooling. Ảnh 64x320 -> lưới 8x40, 64 + 4*(16+32+32+32) = 512 kênh.
    image = Input(shape=(IMG_H, IMG_W, 1), name="image")
    x = Rescaling(1 / 255)(image)
    x = Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = MaxPooling2D(2)(ReLU()(BatchNormalization(momentum=0.9)(x)))              # 32x160
    for growth, pool in [(16, (2, 2)), (32, (2, 1)), (32, (1, 2)), (32, None)]:   # 16x80, 8x80, 8x40, 8x40
        x = BatchNormalization(momentum=0.9)(dense_block(x, 4, growth))
        if pool:
            x = MaxPooling2D(pool)(x)
    x = Reshape((-1, 512))(x)                                   # 320 vector, mỗi vector 512 chiều
    features = PositionEmbedding()(Dense(UNITS)(x))
    # Trạng thái đầu của RNN lấy từ trung bình 320 vector ảnh: LSTM cần h0 và c0, GRU chỉ cần h0.
    pooled = GlobalAveragePooling1D()(features)
    init_states = [Dense(UNITS, activation="tanh")(pooled)]
    if cell == "lstm":
        init_states.append(Dense(UNITS, activation="tanh")(pooled))
    encoder = Model(inputs=image, outputs=[features] + init_states)

    # Các lớp của decoder
    embedding = Embedding(vocab_size, EMB)
    if cell == "lstm":
        rnn = LSTM(UNITS, return_sequences=True, return_state=True)
    else:
        rnn = GRU(UNITS, return_sequences=True, return_state=True)
    # Attention kiểu Luong (tích vô hướng). Không dùng AdditiveAttention (Bahdanau) vì nó tạo mảng
    # batch x 151 x 320 x 512, khoảng 6 GB với batch 64.
    attention = Attention(use_scale=True)
    combine = Dense(UNITS, activation="tanh")
    classifier = Dense(vocab_size)

    # Mô hình để train (teacher forcing): đưa cả chuỗi token đúng vào cùng lúc.
    tokens = Input(shape=(SEQ_LEN - 1,), dtype="int32", name="dec_in")
    out, *_ = rnn(embedding(tokens), initial_state=init_states)
    if use_attention:
        # Gọi giống hệt ở mô hình 1 bước bên dưới (có return_attention_scores) để 2 mô hình dùng chung được lớp này.
        context, _ = attention([out, features], return_attention_scores=True)
        out = Concatenate()([out, context])
    outputs = classifier(combine(out))
    # Bản LSTM giữ tên cũ (attention / no_attention) để dùng tiếp trọng số đã train; bản GRU thêm tiền tố gru_.
    name = ("gru_" if cell == "gru" else "") + ("attention" if use_attention else "no_attention")
    model = Model(inputs=[image, tokens], outputs=outputs, name=name)

    # Mô hình 1 bước để sinh chuỗi: nhận 1 token và trạng thái cũ, trả về điểm của token tiếp theo và trạng thái mới.
    step_token = Input(shape=(1,), dtype="int32")
    step_feats = Input(shape=tuple(features.shape[1:]))
    step_states = [Input(shape=(UNITS,)) for _ in init_states]
    out, *new_states = rnn(embedding(step_token), initial_state=step_states)
    if use_attention:
        # Trả thêm điểm attention trên 320 ô ảnh (để vẽ attention map).
        context, scores = attention([out, step_feats], return_attention_scores=True)
        out = Concatenate()([out, context])
        decoder_step = Model(inputs=[step_token, step_feats] + step_states,
                             outputs=[classifier(combine(out))] + new_states + [scores])
    else:
        # Không attention: decoder chỉ thấy ảnh qua trạng thái đầu nên không nhận feats.
        decoder_step = Model(inputs=[step_token] + step_states, outputs=[classifier(combine(out))] + new_states)
    return model, encoder, decoder_step


def greedy_decode(encoder, decoder_step, images, id_to_token, batch_size=256):
    # Greedy: mỗi bước chọn token có xác suất cao nhất, dừng khi mọi mẫu đã ra <end>.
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
