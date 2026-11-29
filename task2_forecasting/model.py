from tensorflow import keras
from tensorflow.keras import layers

from .preprocessing import HORIZON, LOOKBACK


def build_model(lookback=LOOKBACK, attention=True, history_width=27, calendar_width=5):
    history = keras.Input((lookback, history_width), name="traffic_and_calendar")
    calendar = keras.Input((HORIZON, calendar_width), name="future_calendar")
    memory, state = layers.GRU(24, return_sequences=True, return_state=True)(history)
    decoded = layers.GRU(24, return_sequences=True)(calendar, initial_state=state)
    joined = decoded
    if attention:
        context = layers.Attention(use_scale=True)([decoded, memory])
        joined = layers.Concatenate()([decoded, context])
    output = layers.Reshape((HORIZON,))(layers.Dense(1)(joined))
    model = keras.Model([history, calendar], output)
    model.compile(optimizer="adam", loss="mse")
    return model

