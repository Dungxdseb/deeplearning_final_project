# Task 3: train 1 trong 4 mô hình, chọn bằng CELL và USE_ATTENTION bên dưới.
# Chạy trên Kaggle (cần GPU): ô 1 là "%%writefile model.py" + nội dung model.py, ô 2 là nội dung file này.
import json
from collections import Counter

import numpy as np
import tensorflow as tf

from model import ARTIFACTS, SEQ_LEN, SPECIALS, PAD, START, END, UNK
from model import load_data, to_gray_array, build_models, greedy_decode

CELL = "lstm"            # "lstm" hoặc "gru"
USE_ATTENTION = True     # True: Model 2, False: Model 1
BATCH_SIZE = 64
EPOCHS = 20


def encode(formula, token_to_id):
    # công thức -> <start> x1 ... xn <end> <pad> ... <pad> (dài SEQ_LEN)
    ids = [START] + [token_to_id.get(t, UNK) for t in formula.split()] + [END]
    return ids + [PAD] * (SEQ_LEN - len(ids))


def masked_accuracy(y_true, y_pred):
    # độ chính xác từng token, không tính các vị trí <pad>
    y_true = tf.cast(y_true, "int32")
    y_hat = tf.cast(tf.argmax(y_pred, axis=-1), "int32")
    correct = tf.cast(tf.equal(y_hat, y_true), "float32")
    mask = tf.cast(tf.not_equal(y_true, PAD), "float32")
    return tf.reduce_sum(correct * mask) / tf.reduce_sum(mask)


tf.keras.utils.set_random_seed(42)
print("GPU:", tf.config.list_physical_devices("GPU"))
ARTIFACTS.mkdir(exist_ok=True)

# load the dataset
ds = load_data()
train_formulas = ds["train"]["formula"]
val_formulas = ds["val"]["formula"]
print("Train:", len(train_formulas), "| Val:", len(val_formulas))
print("Cong thuc dau tien:", train_formulas[0])

# từ điển token, xây từ tập train
counts = Counter(t for f in train_formulas for t in f.split())
id_to_token = SPECIALS + sorted(counts, key=lambda t: (-counts[t], t))
token_to_id = {t: i for i, t in enumerate(id_to_token)}
(ARTIFACTS / "vocab.json").write_text(json.dumps(id_to_token, ensure_ascii=False), encoding="utf-8")
print("So token trong tu dien:", len(id_to_token))

# teacher forcing: đầu vào là ảnh và <start> x1 ... xn, đầu ra cần đoán là x1 ... xn <end>
Y_train = np.array([encode(f, token_to_id) for f in train_formulas], dtype="int32")
Y_val = np.array([encode(f, token_to_id) for f in val_formulas], dtype="int32")
X_train = [to_gray_array(ds["train"]), Y_train[:, :-1]]
X_val = [to_gray_array(ds["val"]), Y_val[:, :-1]]
y_train = Y_train[:, 1:]
y_val = Y_val[:, 1:]
print("X_train:", X_train[0].shape, X_train[1].shape, "| y_train:", y_train.shape)
print("X_val:", X_val[0].shape, X_val[1].shape, "| y_val:", y_val.shape)

# define model
model, encoder, decoder_step = build_models(CELL, USE_ATTENTION, len(id_to_token))
model.summary()

# compile the model
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=PAD),
              metrics=[masked_accuracy])

# fit the model, giữ trọng số có val_loss thấp nhất
checkpoint = tf.keras.callbacks.ModelCheckpoint(str(ARTIFACTS / f"{model.name}.weights.h5"), monitor="val_loss",
                                                save_best_only=True, save_weights_only=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5)
early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=2,
                    validation_data=(X_val, y_val), callbacks=[checkpoint, reduce_lr, early_stop])
history = {key: [float(v) for v in values] for key, values in history.history.items()}
(ARTIFACTS / f"history_{model.name}.json").write_text(json.dumps(history), encoding="utf-8")

# make a prediction: 5 công thức đầu của tập val
y_pred = greedy_decode(encoder, decoder_step, X_val[0][:5], id_to_token)
for i in range(5):
    print("Thuc te:", " ".join(val_formulas[i].split()))
    print("Du bao: ", y_pred[i], "\n")
print("Saved to", ARTIFACTS)
