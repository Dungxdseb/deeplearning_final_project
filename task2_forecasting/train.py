import json
import numpy as np
import tensorflow as tf

from .preprocessing import prepare, make_split, VALIDATION_START, TEST_START
from .preprocessing import TASK_DIR
from .evaluate import evaluate
from .metrics import scores
from .model import build_model


ARTIFACTS = TASK_DIR / "artifacts"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    times, volume, calendar, metadata = prepare()
    train_end, val_end = np.searchsorted(times, [VALIDATION_START, TEST_START])
    def train_one(name, lookback, method, attention):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        output = ARTIFACTS / name
        output.mkdir(parents=True, exist_ok=True)
        train = make_split(times, volume, calendar, metadata, 0, train_end, method, lookback)
        val = make_split(times, volume, calendar, metadata, train_end, val_end, method, lookback)
        model = build_model(lookback, attention, len(metadata["features"]), len(metadata["decoder_features"]))
        history = model.fit(
            train[0], (train[1] - metadata["mean"]) / metadata["scale"],
            validation_data=(val[0], (val[1] - metadata["mean"]) / metadata["scale"]),
            batch_size=256, epochs=20, verbose=2,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
        predicted = model.predict(val[0], verbose=0) * metadata["scale"] + metadata["mean"]
        predicted = np.maximum(predicted, 0.0)
        result = evaluate(val[1], predicted, val[3])
        result["coverage"] = val[4]
        result["coverage"]["evaluable_fraction"] = val[4]["evaluable"] / val[4]["candidates"]
        model.save(output / "model.keras")
        save_json(output / "preprocessing.json", dict(metadata, method=method, lookback=lookback, attention=attention))
        save_json(output / "history.json", history.history)
        save_json(output / "validation.json", result)
        return val, predicted, result

    reports = {}
    origins = {}
    errors = {}
    configs = {}
    for lookback in (12, 24):
        for method in ("complete", "hybrid", "profile"):
            name = f"{lookback}h_{method}_attention"
            val, predicted, report = train_one(name, lookback, method, True)
            configs[name] = (lookback, method)
            reports[name] = report
            origins[name] = val[2][:, 0]
            errors[name] = np.abs(val[1] - predicted).mean(axis=1)
            missing = val[3] != "complete"
            if missing.any():
                report["missing_history"] = scores(val[1][missing], predicted[missing])

    # Compare each pair of lookbacks on matching forecast hours.
    for name, (lookback, method) in configs.items():
        other_lookback = 24 if lookback == 12 else 12
        other = f"{other_lookback}h_{method}_attention"
        matched = np.isin(origins[name], origins[other])
        reports[name]["paired_lookback_MAE"] = float(errors[name][matched].mean())

    # Rank on each model's valid windows, including histories with gaps.
    # Report paired scores separately because coverage differs between models.
    selected = min(configs, key=lambda name: (
        reports[name]["overall"]["MAE"], -len(origins[name])))
    for name, report in reports.items():
        save_json(ARTIFACTS / name / "validation.json", report)

    lookback, method = configs[selected]
    baseline = f"{lookback}h_{method}_no_attention"
    _, _, reports[baseline] = train_one(baseline, lookback, method, False)
    test = make_split(times, volume, calendar, metadata, val_end, len(times), method, lookback)
    test_results = {}
    for name in (selected, baseline):
        output = ARTIFACTS / name
        model = tf.keras.models.load_model(output / "model.keras")
        predicted = model.predict(test[0], verbose=0) * metadata["scale"] + metadata["mean"]
        predicted = np.maximum(predicted, 0.0)
        test_results[name] = evaluate(test[1], predicted, test[3])
        save_json(output / "test.json", test_results[name])
        np.savez_compressed(output / "test_predictions.npz", actual=test[1], predicted=predicted,
                            target_times=times[test[2]], groups=test[3])
    save_json(ARTIFACTS / "comparison.json", dict(selected=selected, validation=reports,
              selection_rule="lowest validation MAE on all eligible windows, then highest coverage",
              test=test_results, test_coverage=test[4]))
    print("Selected:", selected)


if __name__ == "__main__":
    main()
