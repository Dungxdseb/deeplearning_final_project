from tensorflow import keras
from tensorflow.keras import layers

from .preprocessing import HORIZON, LOOKBACK


def build_model(attention=True, history_width=27, calendar_width=5):
    # attention: True de dung attention, False de dung decoder truc tiep.
    # history_width: so dac trung moi gio lich su; calendar_width: so dac trung moi gio tuong lai.
    # Encoder nhan 24 gio lich su; decoder nhan lich cua nam gio can du bao.
    history = keras.Input((LOOKBACK, history_width), name="traffic_and_calendar")
    calendar = keras.Input((HORIZON, calendar_width), name="future_calendar")
    # GRU 24 units tao memory va trang thai cuoi de khoi tao decoder.
    encoder_outputs, encoder_state = layers.GRU(24, return_sequences=True, return_state=True)(history)
    decoder_outputs = layers.GRU(24, return_sequences=True)(calendar, initial_state=encoder_state)
    # Attention mot dau dung decoder lam query, memory encoder lam key/value.
    # Phien ban khong attention dung truc tiep dau ra decoder.
    decoder_features = decoder_outputs
    if attention:
        context = layers.Attention(use_scale=True)([decoder_outputs, encoder_outputs])
        decoder_features = layers.Concatenate()([decoder_outputs, context])
    # Moi buoc tra mot luu luong chuan hoa; gom thanh vector nam gia tri.
    output = layers.Reshape((HORIZON,))(layers.Dense(1)(decoder_features))
    model = keras.Model([history, calendar], output)
    model.compile(optimizer="adam", loss="mse")
    return model
