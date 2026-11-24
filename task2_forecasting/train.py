import json
import numpy as np
import tensorflow as tf

from .preprocessing import prepare, make_split, VALIDATION_START, TEST_START
from .data import TASK_DIR
from .evaluate import evaluate
from .model import build_model


ARTIFACTS = TASK_DIR / "artifacts"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    times, volume, calendar, metadata = prepare()
    train_end, val_end = np.searchsorted(times, [VALIDATION_START, TEST_START])
    results = {}
    for method in ("complete", "hybrid", "profile"):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        output = ARTIFACTS / method
        output.mkdir(parents=True, exist_ok=True)
        train = make_split(times, volume, calendar, metadata, 0, train_end, method)
        val = make_split(times, volume, calendar, metadata, train_end, val_end, method)
        model = build_model()
        history = model.fit(
            train[0], (train[1] - metadata["mean"]) / metadata["scale"],
            validation_data=(val[0], (val[1] - metadata["mean"]) / metadata["scale"]),
            batch_size=256, epochs=20, verbose=2,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        predicted = model.predict(val[0], verbose=0) * metadata["scale"] + metadata["mean"]
        results[method] = evaluate(val[1], predicted, val[3])
        results[method]["coverage"] = val[4]
        model.save(output / "model.keras")
        save_json(output / "preprocessing.json", dict(metadata, method=method))
        save_json(output / "history.json", history.history)
        save_json(output / "validation.json", results[method])
    # Compare the two imputation methods on exactly the same validation origins.
    selected = min(("hybrid", "profile"), key=lambda name: results[name]["overall"]["MAE"])
    model = tf.keras.models.load_model(ARTIFACTS / selected / "model.keras")
    test = make_split(times, volume, calendar, metadata, val_end, len(times), selected)
    predicted = model.predict(test[0], verbose=0) * metadata["scale"] + metadata["mean"]
    report = dict(selected=selected, validation=results,
                  test=evaluate(test[1], predicted, test[3]), test_coverage=test[4])
    save_json(ARTIFACTS / "comparison.json", report)
    np.savez_compressed(ARTIFACTS / selected / "test_predictions.npz",
                        actual=test[1], predicted=predicted, target_times=times[test[2]], groups=test[3])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
