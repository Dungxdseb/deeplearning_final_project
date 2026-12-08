from pathlib import Path
from tensorflow.keras import Model, layers
from data import SEQ_LEN

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"  # noi luu trong so
EMB = 256  # kich thuoc vector embedding cua moi token
UNITS = 512  # kich thuoc trang thai LSTM/GRU va moi vector anh

class PositionEmbedding(layers.Layer):  # cong vector vi tri (hoc duoc) vao 320 vector anh
    def build(self, input_shape):
        self.pos = self.add_weight(shape=input_shape[1:], initializer="random_normal")

    def call(self, x):
        return x + self.pos

def dense_block(x, n_layers, growth):  # 1 khoi DenseNet gom n_layers lop
    for _ in range(n_layers):
        y = layers.BatchNormalization(momentum=0.9)(x)
        y = layers.ReLU()(y)
        y = layers.Conv2D(4 * growth, 1, use_bias=False)(y)  # conv 1x1 (bottleneck)
        y = layers.BatchNormalization(momentum=0.9)(y)
        y = layers.ReLU()(y)
        y = layers.Conv2D(growth, 3, padding="same", use_bias=False)(y)  # conv 3x3 tao growth kenh moi
        x = layers.Concatenate()([x, y])  # noi kenh moi vao sau kenh cu
    return x

def build_models(cell, use_attention, vocab_size):  # tra ve model (train), encoder, decoder_step (du doan)
    image = layers.Input(shape=(64, 320, 1))  # encoder: anh xam 64x320
    x = layers.Rescaling(1 / 255)(image)  # 0-255 -> 0-1
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)  # 64x320 -> 32x160
    for growth, pool in [(16, (2, 2)), (32, (2, 1)), (32, (1, 2)), (32, None)]:
        x = dense_block(x, 4, growth)  # 4 khoi dense -> luoi 8x40, 512 kenh
        x = layers.BatchNormalization(momentum=0.9)(x)
        if pool:
            x = layers.MaxPooling2D(pool)(x)
    x = layers.Reshape((320, 512))(x)  # luoi 8x40 -> 320 vector, moi vector 512 so
    features = PositionEmbedding()(layers.Dense(UNITS)(x))  # chieu ve UNITS chieu + vector vi tri
    pooled = layers.GlobalAveragePooling1D()(features)  # trung binh 320 vector, tom tat ca anh
    init_states = [layers.Dense(UNITS, activation="tanh")(pooled)]  # trang thai dau h cua decoder
    if cell == "lstm":  # LSTM can them trang thai dau c
        init_states.append(layers.Dense(UNITS, activation="tanh")(pooled))
    encoder = Model(image, [features] + init_states)  # anh -> features + trang thai dau

    embedding = layers.Embedding(vocab_size, EMB)  # cac lop decoder, dung chung cho model va decoder_step
    if cell == "lstm":
        rnn = layers.LSTM(UNITS, return_sequences=True, return_state=True)
    else:
        rnn = layers.GRU(UNITS, return_sequences=True, return_state=True)
    attention = layers.Attention(use_scale=True)  # attention Luong (tich vo huong)
    combine = layers.Dense(UNITS, activation="tanh")  # tron dau ra RNN voi context
    classifier = layers.Dense(vocab_size)  # 511 diem (logits), moi token 1 diem

    tokens = layers.Input(shape=(SEQ_LEN - 1,), dtype="int32")  # model train (teacher forcing)
    out = rnn(embedding(tokens), initial_state=init_states)[0]
    if use_attention:  # chi Model 2
        context = attention([out, features])
        out = layers.Concatenate()([out, context])
    name = ("gru_" if cell == "gru" else "") + ("attention" if use_attention else "no_attention")
    model = Model([image, tokens], classifier(combine(out)), name=name)  # logits 151 x 511

    step_token = layers.Input(shape=(1,), dtype="int32")  # decoder_step: sinh 1 token moi lan khi du doan
    step_feats = layers.Input(shape=(320, UNITS))  # 320 vector anh tu encoder
    step_states = [layers.Input(shape=(UNITS,)) for _ in init_states]  # trang thai hien tai
    out, *new_states = rnn(embedding(step_token), initial_state=step_states)
    if use_attention:  # chi Model 2
        context = attention([out, step_feats])
        out = layers.Concatenate()([out, context])
    decoder_step = Model([step_token, step_feats] + step_states, [classifier(combine(out))] + new_states)
    return model, encoder, decoder_step