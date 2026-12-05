import json
import shutil
import stat
from pathlib import Path
from matplotlib.figure import Figure
import numpy as np
import tensorflow as tf

from .preprocessing import prepare, make_split, VALIDATION_START, TEST_START, TASK_DIR
from .evaluate import evaluate
from .metrics import scores
from .model import build_model


ARTIFACTS = TASK_DIR / "artifacts"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_loss_plot(output, history):
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    epochs = np.arange(1, len(history["loss"]) + 1)
    ax.plot(epochs, history["loss"], label="Train", color="tab:blue")
    ax.plot(epochs, history["val_loss"], "--", label="Validation", color="tab:orange")
    ax.set(title=f"Training and validation loss\n{output.name}",
           xlabel="Epoch", ylabel="Loss (MSE, standardized traffic volume)")
    ax.set_xticks(epochs)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.savefig(output / "loss.png", dpi=150)


def save_loss_comparison(names):
    fig = Figure(figsize=(14, 7), layout="constrained")
    ax = fig.subplots()
    max_epochs = 0
    for i, name in enumerate(names):
        history = json.loads((ARTIFACTS / name / "history.json").read_text(encoding="utf-8"))
        epochs = np.arange(1, len(history["loss"]) + 1)
        max_epochs = max(max_epochs, len(epochs))
        color = f"C{i}"
        ax.plot(epochs, history["loss"], color=color, label=f"{name} - train")
        ax.plot(epochs, history["val_loss"], "--", color=color, label=f"{name} - val")
    ax.set(title="Training and validation loss — all configurations",
           xlabel="Epoch", ylabel="Loss (MSE, standardized traffic volume)")
    ax.set_xticks(np.arange(1, max_epochs + 1))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)
    path = ARTIFACTS / "loss_comparison.png"
    fig.savefig(path, dpi=150)
    print("Loss comparison:", path)


def remove_readonly(function, path, exc_info):
    if not isinstance(exc_info[1], PermissionError):
        raise exc_info[1]
    # Windows refuses to delete read-only files and directories.
    target = Path(path)
    target.chmod(target.stat().st_mode | stat.S_IWRITE)
    function(path)


def main():
    times, volume, calendar, metadata = prepare()
    mean, scale = metadata["mean"], metadata["scale"]
    train_end, val_end = np.searchsorted(times, [VALIDATION_START, TEST_START])
    # Replace only the experiment directories managed by this training script.
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    generated = {
        f"{hours}h_{method}_{variant}"
        for hours in (12, 24)
        for method in ("complete", "hybrid", "profile")
        for variant in ("attention", "no_attention")
    }
    for output in ARTIFACTS.iterdir():
        if (output.is_dir() and output.name in generated
                and output.resolve().parent == ARTIFACTS.resolve()):
            shutil.rmtree(output, onerror=remove_readonly)
    (ARTIFACTS / "comparison.json").unlink(missing_ok=True)
    (ARTIFACTS / "loss_comparison.png").unlink(missing_ok=True)

    def predict_volume(model, inputs):
        return np.maximum(model.predict(inputs, verbose=0) * scale + mean, 0.0)

    def train_one(name, lookback, method, attention):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(42)
        output = ARTIFACTS / name
        output.mkdir(parents=True, exist_ok=True)
        train = make_split(times, volume, calendar, metadata, 0, train_end, method, lookback)
        val = make_split(times, volume, calendar, metadata, train_end, val_end, method, lookback)
        model = build_model(lookback, attention, len(metadata["features"]), len(metadata["decoder_features"]))
        train_inputs, train_targets = train[:2]
        val_inputs, val_targets = val[:2]
        early_stopping = tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)
        history = model.fit(
            train_inputs, (train_targets - mean) / scale,
            validation_data=(val_inputs, (val_targets - mean) / scale),
            batch_size=256, epochs=20, verbose=2,
            callbacks=[early_stopping])
        predicted = predict_volume(model, val_inputs)
        result = evaluate(val_targets, predicted, val[3])
        result["coverage"] = val[4]
        result["coverage"]["evaluable_fraction"] = val[4]["evaluable"] / val[4]["candidates"]
        model.save(output / "model.keras")
        save_json(output / "preprocessing.json", dict(metadata, method=method, lookback=lookback, attention=attention))
        save_json(output / "history.json", history.history)
        save_loss_plot(output, history.history)
        save_json(output / "validation.json", result)
        return val, predicted, result

    reports = {}
    origins = {}
    errors = {}
    configs = {f"{hours}h_{method}_attention": (hours, method)
               for hours in (12, 24) for method in ("complete", "hybrid", "profile")}
    for name, (lookback, method) in configs.items():
        val, predicted, report = train_one(name, lookback, method, True)
        reports[name] = report
        origins[name] = val[2][:, 0]
        errors[name] = np.abs(val[1] - predicted).mean(axis=1)
        missing = val[3] != "complete"
        if missing.any():
            report["missing_history"] = scores(val[1][missing], predicted[missing])

    common_origins = origins[next(iter(configs))]
    for name in configs:
        common_origins = np.intersect1d(common_origins, origins[name])
    # Compare each pair of lookbacks on matching forecast hours.
    for name, (lookback, method) in configs.items():
        other_lookback = 24 if lookback == 12 else 12
        other_name = f"{other_lookback}h_{method}_attention"
        matched = np.isin(origins[name], origins[other_name])
        reports[name]["paired_lookback_MAE"] = float(errors[name][matched].mean())
        matched = np.isin(origins[name], common_origins)
        reports[name]["selection_MAE"] = float(errors[name][matched].mean())
        reports[name]["selection_windows"] = int(len(common_origins))
    selected = min(configs, key=lambda name: (
        reports[name]["selection_MAE"], -len(origins[name])))
    for name, report in reports.items():
        save_json(ARTIFACTS / name / "validation.json", report)

    lookback, method = configs[selected]
    baseline = f"{lookback}h_{method}_no_attention"
    _, _, reports[baseline] = train_one(baseline, lookback, method, False)
    save_loss_comparison(reports)
    test = make_split(times, volume, calendar, metadata, val_end, len(times), method, lookback)
    test_results = {}
    for name in (selected, baseline):
        output = ARTIFACTS / name
        model = tf.keras.models.load_model(output / "model.keras")
        predicted = predict_volume(model, test[0])
        test_results[name] = evaluate(test[1], predicted, test[3])
        save_json(output / "test.json", test_results[name])
        np.savez_compressed(output / "test_predictions.npz", actual=test[1], predicted=predicted,
                            target_times=times[test[2]], groups=test[3])
    save_json(ARTIFACTS / "comparison.json", dict(selected=selected, validation=reports,
              selection_rule="lowest MAE on validation windows shared by all six configurations, then highest coverage",
              test=test_results, test_coverage=test[4]))
    print("Selected:", selected)


if __name__ == "__main__":
    main()
