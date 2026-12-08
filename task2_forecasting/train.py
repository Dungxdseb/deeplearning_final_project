import json

import numpy as np
import tensorflow as tf

from .preprocessing import prepare, make_split, VALIDATION_START, TEST_START, TASK_DIR, LOOKBACK
from .evaluate import evaluate
from .model import build_model


# Tach file ket qua danh gia khoi model va thong ke can cho predict.
ARTIFACTS = TASK_DIR / "artifacts"
MODELS = TASK_DIR / "saved_models"


def save_json(path, value):
    # path: doi tuong Path chi file JSON can ghi; value: du lieu co the chuyen sang JSON.
    # Luu du lieu dang JSON de evaluate va predict co the doc lai.
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    # Khong nhan tham so; dung du lieu va cau hinh co dinh cua Task 2 de train hai model.
    # Chuan bi cung bo cua so cho hai model de so sanh tren cung du lieu.
    times, volume, calendar, metadata = prepare()
    mean, scale = metadata["mean"], metadata["scale"]
    train_end, val_end = np.searchsorted(times, [VALIDATION_START, TEST_START])
    train = make_split(times, volume, calendar, metadata, 0, train_end)
    validation = make_split(times, volume, calendar, metadata, train_end, val_end)
    test = make_split(times, volume, calendar, metadata, val_end, len(times))
    reports = {"validation": {}, "test": {}}

    # Chi train profile 24 gio, gom phien ban co attention va khong attention.
    configurations = {"24h_profile_attention": True, "24h_profile_no_attention": False}
    for name, attention in configurations.items():
        output = MODELS / name
        output.mkdir(parents=True, exist_ok=True)
        # Dat lai seed cho moi luot va khoi tao model voi dung so dac trung.
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        model = build_model(attention, len(metadata["features"]),
                            len(metadata["decoder_features"]))
        # Theo doi loss validation; dung som va khoi phuc trong so tot nhat.
        early_stopping = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
        model.fit(
            train[0], (train[1] - mean) / scale,
            validation_data=(validation[0], (validation[1] - mean) / scale),
            batch_size=256, epochs=20, verbose=0, callbacks=[early_stopping])
        # Giu model va thong ke train de du bao du lieu moi ma khong can train lai.
        model.save(output / "model.keras")
        save_json(output / "preprocessing.json",
                  dict(metadata, method="profile", lookback=LOOKBACK, attention=attention))

        # Doi du bao ve xe/gio, chan gia tri am va danh gia validation/test.
        for split, data in (("validation", validation), ("test", test)):
            inputs, actual, coverage = data
            predicted = np.maximum(model.predict(inputs, verbose=0) * scale + mean, 0.0)
            result = evaluate(actual, predicted)
            result["coverage"] = coverage
            reports[split][name] = result

    # Chi ghi mot file tong hop ket qua cho ca hai cau hinh.
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    save_json(ARTIFACTS / "comparison.json", reports)


if __name__ == "__main__":
    main()
