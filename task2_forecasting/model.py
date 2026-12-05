from tensorflow import keras
from tensorflow.keras import layers

from .preprocessing import HORIZON, LOOKBACK


def build_model(lookback=LOOKBACK, attention=True, history_width=27, calendar_width=5):
    history = keras.Input((lookback, history_width), name="traffic_and_calendar")
    calendar = keras.Input((HORIZON, calendar_width), name="future_calendar")
    encoder_outputs, encoder_state = layers.GRU(24, return_sequences=True, return_state=True)(history)
    decoder_outputs = layers.GRU(24, return_sequences=True)(calendar, initial_state=encoder_state)
    decoder_features = decoder_outputs
    if attention:
        context = layers.Attention(use_scale=True)([decoder_outputs, encoder_outputs])
        decoder_features = layers.Concatenate()([decoder_outputs, context])
    output = layers.Reshape((HORIZON,))(layers.Dense(1)(decoder_features))
    model = keras.Model([history, calendar], output)
    model.compile(optimizer="adam", loss="mse")
    return model
