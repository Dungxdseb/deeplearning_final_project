from pathlib import Path
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from data import IMG_H, IMG_W, SEQ_LEN

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
EMB = 256
UNITS = 512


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
    # model: để train; encoder: ảnh -> đặc trưng; decoder_step: sinh từng token khi dự đoán.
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
