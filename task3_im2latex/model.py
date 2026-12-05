# Kiến trúc DenseNet + LSTM/GRU, có hoặc không có attention.
from pathlib import Path

from data import IMG_H, IMG_W, SEQ_LEN
from tensorflow.keras.layers import (Attention, BatchNormalization, Concatenate, Conv2D, Dense, Embedding,
                                     GlobalAveragePooling1D, GRU, Input, Layer, LSTM, MaxPooling2D, ReLU,
                                     Rescaling, Reshape)
from tensorflow.keras.models import Model

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"    # trọng số, từ điển, kết quả, hình

MODELS = {
    "no_attention": ("lstm", False),
    "attention": ("lstm", True),
    "gru_no_attention": ("gru", False),
    "gru_attention": ("gru", True),
}

EMB = 256                     # kích thước embedding của token
UNITS = 512                   # số chiều của đặc trưng ảnh và của RNN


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


def build_models(name, vocab_size):
    cell, use_attention = MODELS[name]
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
