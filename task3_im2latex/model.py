# Task 3: các hàm dùng chung cho train.py, evaluate.py, figures.py, eda.py
from pathlib import Path

import numpy as np
from datasets import load_dataset, load_from_disk
from tensorflow.keras import layers
from tensorflow.keras.models import Model

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
LOCAL_DATA = Path(__file__).resolve().parent.parent / "data" / "im2latex-100k"

IMG_H, IMG_W = 64, 320
SEQ_LEN = 152                 # công thức dài nhất 150 token, thêm <start> và <end>
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
PAD, START, END, UNK = range(4)
EMB = 256
UNITS = 512


def load_data():
    # trên máy: đọc bản đã tải bằng get_latex_dataset.py; trên Kaggle: tải từ Hugging Face
    if LOCAL_DATA.exists():
        return load_from_disk(str(LOCAL_DATA))
    return load_dataset("yuntian-deng/im2latex-100k")


def to_gray_array(data):
    # ảnh RGB -> ảnh xám (N, 64, 320, 1), đọc mỗi lần 1000 ảnh cho đỡ tốn RAM
    X = np.empty((len(data), IMG_H, IMG_W, 1), dtype="uint8")
    for start in range(0, len(data), 1000):
        images = data[start:start + 1000]["image"]
        X[start:start + len(images), :, :, 0] = np.stack([np.asarray(im.convert("L")) for im in images])
    return X


def decode_ids(ids, id_to_token):
    # dãy số -> công thức, dừng ở <end>
    tokens = []
    for i in ids:
        if i == END:
            break
        if i != START:
            tokens.append(id_to_token[i])
    return " ".join(tokens)


class PositionEmbedding(layers.Layer):
    # cộng một vector học được vào mỗi ô của lưới 8x40, để decoder biết ô đó nằm ở đâu trên ảnh
    def build(self, input_shape):
        self.pos = self.add_weight(shape=tuple(input_shape[1:]), initializer="random_normal", name="pos")

    def call(self, x):
        return x + self.pos


def dense_block(x, n_layers, growth):
    # mỗi lớp nhận đặc trưng của mọi lớp trước (nối theo kênh) nên giữ được chi tiết nhỏ như chỉ số trên, dưới
    for _ in range(n_layers):
        y = layers.BatchNormalization(momentum=0.9)(x)
        y = layers.ReLU()(y)
        y = layers.Conv2D(4 * growth, 1, use_bias=False)(y)
        y = layers.BatchNormalization(momentum=0.9)(y)
        y = layers.ReLU()(y)
        y = layers.Conv2D(growth, 3, padding="same", use_bias=False)(y)
        x = layers.Concatenate()([x, y])
    return x


def build_models(cell, use_attention, vocab_size):
    # Trả về 3 mô hình dùng chung các lớp, tức là dùng chung trọng số:
    #   model: để train; encoder: ảnh -> đặc trưng; decoder_step: sinh từng token khi dự đoán.
    # BatchNormalization dùng momentum 0.9: với mặc định 0.99, mô hình bỏ qua ảnh khi tự sinh chuỗi.

    # encoder DenseNet: ảnh 64x320 -> lưới 8x40, mỗi ô 64 + 4*(16+32+32+32) = 512 kênh
    image = layers.Input(shape=(IMG_H, IMG_W, 1), name="image")
    x = layers.Rescaling(1 / 255)(image)
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    for growth, pool in [(16, (2, 2)), (32, (2, 1)), (32, (1, 2)), (32, None)]:
        x = dense_block(x, 4, growth)
        x = layers.BatchNormalization(momentum=0.9)(x)
        if pool:
            x = layers.MaxPooling2D(pool)(x)
    x = layers.Reshape((320, 512))(x)
    features = PositionEmbedding()(layers.Dense(UNITS)(x))
    # trạng thái đầu của decoder lấy từ trung bình 320 vector ảnh; LSTM cần h và c, GRU chỉ cần h
    pooled = layers.GlobalAveragePooling1D()(features)
    init_states = [layers.Dense(UNITS, activation="tanh")(pooled)]
    if cell == "lstm":
        init_states.append(layers.Dense(UNITS, activation="tanh")(pooled))
    encoder = Model(inputs=image, outputs=[features] + init_states)

    # các lớp của decoder
    embedding = layers.Embedding(vocab_size, EMB)
    if cell == "lstm":
        rnn = layers.LSTM(UNITS, return_sequences=True, return_state=True)
    else:
        rnn = layers.GRU(UNITS, return_sequences=True, return_state=True)
    # attention kiểu Luong; không dùng AdditiveAttention (Bahdanau) vì cần khoảng 6 GB RAM với batch 64
    attention = layers.Attention(use_scale=True)
    combine = layers.Dense(UNITS, activation="tanh")
    classifier = layers.Dense(vocab_size)

    # model để train (teacher forcing): đưa cả chuỗi token đúng vào một lần
    tokens = layers.Input(shape=(SEQ_LEN - 1,), dtype="int32", name="dec_in")
    out = rnn(embedding(tokens), initial_state=init_states)[0]
    if use_attention:
        # phải có return_attention_scores=True giống decoder_step thì 2 mô hình mới dùng chung được lớp này
        context, _ = attention([out, features], return_attention_scores=True)
        out = layers.Concatenate()([out, context])
    outputs = classifier(combine(out))
    # tên mô hình cũng là tên file trọng số
    name = "attention" if use_attention else "no_attention"
    if cell == "gru":
        name = "gru_" + name
    model = Model(inputs=[image, tokens], outputs=outputs, name=name)

    # decoder_step: nhận 1 token và trạng thái cũ, trả về điểm của token tiếp theo và trạng thái mới
    step_token = layers.Input(shape=(1,), dtype="int32")
    step_feats = layers.Input(shape=(320, UNITS))      # Model 1 nhận nhưng không dùng
    step_states = [layers.Input(shape=(UNITS,)) for _ in init_states]
    out, *new_states = rnn(embedding(step_token), initial_state=step_states)
    if use_attention:
        context, scores = attention([out, step_feats], return_attention_scores=True)
        out = layers.Concatenate()([out, context])
    outputs = [classifier(combine(out))] + new_states
    if use_attention:
        outputs.append(scores)                         # điểm attention, để vẽ attention map
    decoder_step = Model(inputs=[step_token, step_feats] + step_states, outputs=outputs)
    return model, encoder, decoder_step


def greedy_decode(encoder, decoder_step, images, id_to_token, batch_size=256):
    # greedy: mỗi bước chọn token có xác suất cao nhất
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        token = np.full((len(feats), 1), START, dtype="int32")
        done = np.zeros(len(feats), dtype=bool)
        steps = []
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token, feats] + states)
            states = outputs[1:1 + len(states)]
            next_token = outputs[0][:, 0].argmax(axis=1)
            steps.append(next_token)
            token = next_token.reshape(-1, 1).astype("int32")
            done |= next_token == END
            if done.all():
                break
        results += [decode_ids(row, id_to_token) for row in np.stack(steps, axis=1)]
    return results


def beam_search_decode(encoder, decoder_step, images, id_to_token, beam_size=5, batch_size=64):
    # Beam search: mỗi bước giữ k chuỗi có tổng log-xác suất cao nhất (greedy chỉ giữ 1).
    # Cuối cùng chọn chuỗi có log-xác suất trung bình mỗi token cao nhất, để không thiên vị chuỗi ngắn.
    # k chuỗi của ảnh thứ i nằm ở các hàng i*k ... i*k+k-1.
    k = beam_size
    results = []
    for start in range(0, len(images), batch_size):
        feats, *states = encoder.predict_on_batch(images[start:start + batch_size])
        b = len(feats)
        feats = np.repeat(feats, k, axis=0)
        states = [np.repeat(s, k, axis=0) for s in states]
        token = np.full((b * k, 1), START, dtype="int32")
        scores = np.tile([0.0] + [-np.inf] * (k - 1), b)     # bước đầu chỉ mở 1 chuỗi, tránh k chuỗi giống nhau
        finished = np.zeros(b * k, dtype=bool)
        lengths = np.zeros(b * k)
        history = np.zeros((b * k, 0), dtype="int32")
        for _ in range(SEQ_LEN - 1):
            outputs = decoder_step.predict_on_batch([token, feats] + states)
            logits = outputs[0][:, 0].astype("float64")
            logits -= logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))   # log-softmax
            # chuỗi đã ra <end> thì chỉ nối thêm <end>, điểm giữ nguyên
            logp[finished] = -np.inf
            logp[finished, END] = 0.0
            vocab = logp.shape[1]
            # điểm của mọi cách nối 1 token vào k chuỗi, rồi giữ k cách tốt nhất của mỗi ảnh
            total = (scores[:, None] + logp).reshape(b, k * vocab)
            best = np.argsort(-total, axis=1)[:, :k]
            parent = (best // vocab + np.arange(b)[:, None] * k).ravel()   # chuỗi cũ được nối tiếp
            new_token = (best % vocab).ravel()
            scores = np.take_along_axis(total, best, axis=1).ravel()
            history = np.concatenate([history[parent], new_token[:, None]], axis=1)
            lengths = lengths[parent] + ~finished[parent]                  # độ dài tính đến <end>
            finished = finished[parent] | (new_token == END)
            states = [s[parent] for s in outputs[1:1 + len(states)]]
            token = new_token[:, None].astype("int32")
            if finished.all():
                break
        best_beam = (scores / lengths).reshape(b, k).argmax(axis=1) + np.arange(b) * k
        results += [decode_ids(history[i], id_to_token) for i in best_beam]
    return results
