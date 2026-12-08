from pathlib import Path
from tensorflow.keras import Model, layers
from data import SEQ_LEN

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
EMB = 256
UNITS = 512

class PositionEmbedding(layers.Layer):
    def build(self, input_shape):
        self.pos = self.add_weight(shape=input_shape[1:], initializer="random_normal")

    def call(self, x):
        return x + self.pos

def dense_block(x, n_layers, growth):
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
    image = layers.Input(shape=(64, 320, 1))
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
    pooled = layers.GlobalAveragePooling1D()(features)
    init_states = [layers.Dense(UNITS, activation="tanh")(pooled)]
    if cell == "lstm":
        init_states.append(layers.Dense(UNITS, activation="tanh")(pooled))
    encoder = Model(image, [features] + init_states)

    embedding = layers.Embedding(vocab_size, EMB)
    if cell == "lstm":
        rnn = layers.LSTM(UNITS, return_sequences=True, return_state=True)
    else:
        rnn = layers.GRU(UNITS, return_sequences=True, return_state=True)
    attention = layers.Attention(use_scale=True)
    combine = layers.Dense(UNITS, activation="tanh")
    classifier = layers.Dense(vocab_size)

    tokens = layers.Input(shape=(SEQ_LEN - 1,), dtype="int32")
    out = rnn(embedding(tokens), initial_state=init_states)[0]
    if use_attention:
        context = attention([out, features])
        out = layers.Concatenate()([out, context])
    name = ("gru_" if cell == "gru" else "") + ("attention" if use_attention else "no_attention")
    model = Model([image, tokens], classifier(combine(out)), name=name)

    step_token = layers.Input(shape=(1,), dtype="int32")
    step_feats = layers.Input(shape=(320, UNITS))
    step_states = [layers.Input(shape=(UNITS,)) for _ in init_states]
    out, *new_states = rnn(embedding(step_token), initial_state=step_states)
    if use_attention:
        context = attention([out, step_feats])
        out = layers.Concatenate()([out, context])
    decoder_step = Model([step_token, step_feats] + step_states, [classifier(combine(out))] + new_states)
    return model, encoder, decoder_step