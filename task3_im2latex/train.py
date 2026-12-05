# Task 3 (im2latex-100k): train 1 mô hình DenseNet + LSTM/GRU, có hoặc không có attention.
# Chạy: python task3_im2latex/train.py (nên dùng GPU).
# Chọn một trong bốn tên ở MODELS trong model.py.
import json
from collections import Counter

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

from data import PAD, SPECIALS, encode, load_data, to_gray_array
from model import ARTIFACTS, build_models

MODEL = "attention"  # no_attention, attention, gru_no_attention, gru_attention
BATCH_SIZE = 64
EPOCHS = 20


# độ chính xác từng token, bỏ qua <pad>
def masked_accuracy(y_true, y_pred):
    y_true = tf.cast(y_true, "int32")
    correct = tf.cast(tf.equal(tf.cast(tf.argmax(y_pred, axis=-1), "int32"), y_true), "float32")
    mask = tf.cast(tf.not_equal(y_true, PAD), "float32")
    return tf.reduce_sum(correct * mask) / tf.reduce_sum(mask)


def main():
    print("GPU:", tf.config.list_physical_devices("GPU"))
    ARTIFACTS.mkdir(exist_ok=True)

    # load the dataset (đã chia sẵn train / val / test; ở đây chỉ dùng train và val)
    ds = load_data()
    train_formulas = ds["train"]["formula"]
    val_formulas = ds["val"]["formula"]
    print("Train:", len(train_formulas), "| Val:", len(val_formulas))

    # từ điển token, xây từ tập train, sắp theo tần suất giảm dần
    counts = Counter(t for f in train_formulas for t in f.split())
    id_to_token = SPECIALS + sorted(counts, key=lambda t: (-counts[t], t))
    token_to_id = {t: i for i, t in enumerate(id_to_token)}
    (ARTIFACTS / "vocab.json").write_text(json.dumps(id_to_token, ensure_ascii=False), encoding="utf-8")
    print("So token trong tu dien:", len(id_to_token))

    # đầu vào và đầu ra của mô hình (teacher forcing)
    # đầu vào: ảnh xám và chuỗi token đúng <start> x1 ... xn; đầu ra cần đoán: x1 ... xn <end>
    Y_train = np.array([encode(f, token_to_id) for f in train_formulas], dtype="int32")
    Y_val = np.array([encode(f, token_to_id) for f in val_formulas], dtype="int32")
    X_train = [to_gray_array(ds["train"]), Y_train[:, :-1]]
    X_val = [to_gray_array(ds["val"]), Y_val[:, :-1]]
    y_train = Y_train[:, 1:]
    y_val = Y_val[:, 1:]
    print("X_train:", X_train[0].shape, X_train[1].shape, "| y_train:", y_train.shape)
    print("X_val:", X_val[0].shape, X_val[1].shape, "| y_val:", y_val.shape)

    # define model
    model, _, _ = build_models(MODEL, len(id_to_token))
    model.summary()

    # compile the model: cross-entropy trên từng token, bỏ qua <pad>
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss=SparseCategoricalCrossentropy(from_logits=True, ignore_class=PAD),
                  metrics=[masked_accuracy])

    # fit the model: lưu trọng số có val_loss thấp nhất, giảm learning rate một nửa khi val_loss không giảm sau 1 epoch,
    # dừng khi val_loss không giảm sau 3 epoch
    checkpoint = ModelCheckpoint(str(ARTIFACTS / f"{model.name}.weights.h5"), monitor="val_loss",
                                 save_best_only=True, save_weights_only=True)
    reduce_lr = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5)
    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2,
                        validation_data=(X_val, y_val), callbacks=[checkpoint, reduce_lr, early_stop])
    history = {key: [float(v) for v in values] for key, values in history.history.items()}
    (ARTIFACTS / f"history_{model.name}.json").write_text(json.dumps(history), encoding="utf-8")

    print("Saved to", ARTIFACTS)


if __name__ == "__main__":
    main()
