"""Window-local imputation using statistics fitted on observed training values."""
import numpy as np

from .data import LOOKBACK, load_hourly, window_indices

VALIDATION_START = np.datetime64("2017-05-10T05")
TEST_START = np.datetime64("2018-01-19T15")


def calendar_features(times):
    hours = times.astype("int64") % 24
    weekdays = (times.astype("datetime64[D]").astype("int64") + 3) % 7
    angles = np.column_stack((hours / 24, weekdays / 7)) * (2 * np.pi)
    return np.column_stack((np.sin(angles), np.cos(angles))).astype("float32"), weekdays, hours


def prepare():
    observed_times, observed_volume, _ = load_hourly()
    times = np.arange(observed_times[0], observed_times[-1] + np.timedelta64(1, "h"))
    volume = np.full(len(times), np.nan, dtype="float32")
    volume[np.searchsorted(times, observed_times)] = observed_volume
    calendar, weekdays, hours = calendar_features(times)
    train = (times < VALIDATION_START) & np.isfinite(volume)
    mean, scale = float(volume[train].mean()), float(volume[train].std())
    profile = np.empty((7, 24))
    for day in range(7):
        for hour in range(24):
            values = volume[train & (weekdays == day) & (hours == hour)]
            if not len(values):
                values = volume[train & ((weekdays >= 5) == (day >= 5)) & (hours == hour)]
            profile[day, hour] = np.median(values) if len(values) else np.median(volume[train])
    metadata = dict(mean=mean, scale=scale, profile=profile.tolist(),
                    validation_start=str(VALIDATION_START), test_start=str(TEST_START),
                    features=["volume", "missing", "hour_sin", "weekday_sin", "hour_cos", "weekday_cos"])
    return times, volume, calendar, metadata


def encode_history(history, calendar, times, metadata, method):
    if method not in ("complete", "hybrid", "profile"):
        raise ValueError("Unknown imputation method")
    missing = ~np.isfinite(history)
    limit = 0 if method == "complete" else 1
    if np.any(missing.sum(axis=1) > limit):
        raise ValueError("History exceeds missing-hour limit")
    filled = history.copy()
    rows, columns = np.where(missing)
    _, weekdays, hours = calendar_features(times.reshape(-1))
    profile = np.asarray(metadata["profile"])
    replacements = profile[weekdays, hours].reshape(history.shape)
    filled[missing] = replacements[missing]
    if method == "hybrid":
        interior = (columns > 0) & (columns < LOOKBACK - 1)
        r, c = rows[interior], columns[interior]
        filled[r, c] = (history[r, c-1] + history[r, c+1]) / 2
    scaled = (filled - metadata["mean"]) / metadata["scale"]
    return np.concatenate((scaled[..., None], missing[..., None], calendar), axis=-1).astype("float32")


def make_split(times, volume, calendar, metadata, start, stop, method):
    past, future = window_indices(times, start, stop)
    counts = (~np.isfinite(volume[past])).sum(axis=1)
    input_valid = counts <= (0 if method == "complete" else 1)
    labels_valid = np.isfinite(volume[future]).all(axis=1)
    coverage = dict(candidates=len(past), predictable=int(input_valid.sum()),
                    evaluable=int((input_valid & labels_valid).sum()))
    past, future = past[input_valid & labels_valid], future[input_valid & labels_valid]
    history = volume[past]
    missing = ~np.isfinite(history)
    groups = np.full(len(past), "complete", dtype="<U10")
    groups[missing.any(axis=1)] = "interior"
    groups[missing[:, 0]] = "first"
    groups[missing[:, -1]] = "last"
    encoded = encode_history(history, calendar[past], times[past], metadata, method)
    return (encoded, calendar[future]), volume[future], future, groups, coverage
