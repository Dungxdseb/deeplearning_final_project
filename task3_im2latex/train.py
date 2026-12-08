import tensorflow as tf
from data import PAD, load_data, build_vocab, to_images, to_ids
from model import ARTIFACTS, build_models

CELL = "lstm"
USE_ATTENTION = True

def masked_accuracy(y_true, y_pred):
    y_true = tf.cast(y_true, "int32")
    mask = tf.cast(y_true != PAD, "float32")
    correct = tf.cast(tf.argmax(y_pred, axis=-1, output_type="int32") == y_true, "float32")
    return tf.reduce_sum(correct * mask) / tf.reduce_sum(mask)

ds = load_data()
vocab = build_vocab(ds["train"]["formula"])
Y_train = to_ids(ds["train"]["formula"], vocab)
Y_val = to_ids(ds["val"]["formula"], vocab)
X_train = [to_images(ds["train"]), Y_train[:, :-1]]
X_val = [to_images(ds["val"]), Y_val[:, :-1]]

model, _, _ = build_models(CELL, USE_ATTENTION, len(vocab))
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=PAD),
              metrics=[masked_accuracy])
model.fit(X_train, Y_train[:, 1:], validation_data=(X_val, Y_val[:, 1:]), epochs=20, batch_size=64, verbose=2,
          callbacks=[tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=1, min_lr=1e-5),
                     tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

ARTIFACTS.mkdir(exist_ok=True)
model.save_weights(ARTIFACTS / f"{model.name}.weights.h5")