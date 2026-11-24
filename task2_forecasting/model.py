from tensorflow import keras
from tensorflow.keras import layers

from .data import HORIZON, LOOKBACK


def build_model():
    history = keras.Input((LOOKBACK, 6), name="traffic_and_calendar")
    calendar = keras.Input((HORIZON, 4), name="future_calendar")
    memory, state = layers.GRU(24, return_sequences=True, return_state=True)(history)
    decoded = layers.GRU(24, return_sequences=True)(calendar, initial_state=state)
    context = layers.Attention(use_scale=True)([decoded, memory])
    joined = layers.Concatenate()([decoded, context])
    output = layers.Reshape((HORIZON,))(layers.Dense(1)(joined))
    model = keras.Model([history, calendar], output)
    model.compile(optimizer="adam", loss="mse")
    return model

