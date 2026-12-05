"""Prepare hourly traffic data and model inputs using training statistics."""
from pathlib import Path

import numpy as np
import pandas as pd

TASK_DIR = Path(__file__).resolve().parent
RAW = TASK_DIR / "data/raw/Metro_Interstate_Traffic_Volume.csv"
PROCESSED = TASK_DIR / "data/processed/traffic_hourly.csv"
LOOKBACK = 24
HORIZON = 5
VALIDATION_START = np.datetime64("2017-05-10T05")
TEST_START = np.datetime64("2018-01-19T15")
NUMERIC_WEATHER = ["temp", "rain_1h", "snow_1h", "clouds_all"]
CALENDAR_COLUMNS = ["hour_sin", "weekday_sin", "hour_cos", "weekday_cos", "is_holiday"]


def calendar_features(times):
    hours = times.astype("int64") % 24
    weekdays = (times.astype("datetime64[D]").astype("int64") + 3) % 7
    angles = np.column_stack((hours / 24, weekdays / 7)) * (2 * np.pi)
    return np.column_stack((np.sin(angles), np.cos(angles))).astype("float32"), weekdays, hours



def build_hourly_table(path=RAW):
    """Aggregate observations before any split-dependent imputation."""
    raw = pd.read_csv(path, keep_default_na=False, na_values=[""])
    stamps = raw["date_time"].astype("string").str.strip()
    # Slash dates use month/day/year. ISO dates retain their explicit order.
    slash = stamps.str.contains("/", na=False)
    parsed = pd.to_datetime(stamps.where(~slash), format="ISO8601", errors="coerce")
    parsed.loc[slash] = pd.to_datetime(
        stamps.loc[slash], format="%m/%d/%Y %H:%M", errors="coerce")
    with_seconds = slash & parsed.isna()
    parsed.loc[with_seconds] = pd.to_datetime(
        stamps.loc[with_seconds], format="%m/%d/%Y %H:%M:%S", errors="coerce")
    text = raw["traffic_volume"].astype("string").str.strip().replace("", pd.NA)
    traffic = pd.to_numeric(text, errors="coerce")
    raw["traffic_volume"] = traffic.astype("float64")
    raw["date_time"] = parsed
    raw = raw.set_index("date_time")
    grouped = raw.groupby(level=0)
    hourly = grouped["traffic_volume"].first().to_frame()
    numeric = raw[NUMERIC_WEATHER].copy()
    numeric["temp"] = numeric["temp"].where(numeric["temp"] > 0)
    numeric["rain_1h"] = numeric["rain_1h"].where(
        (numeric["rain_1h"] >= 0) & (numeric["rain_1h"] != 9831.3))
    numeric["snow_1h"] = numeric["snow_1h"].where(numeric["snow_1h"] >= 0)
    numeric["clouds_all"] = numeric["clouds_all"].where(numeric["clouds_all"].between(0, 100))
    hourly = hourly.join(numeric.groupby(level=0).median()).asfreq("h")
    weather = pd.get_dummies(raw["weather_main"], prefix="weather", dtype=int)
    weather = weather.groupby(level=0).max().reindex(hourly.index, fill_value=0)
    weather["weather_main_missing"] = weather.sum(axis=1).eq(0).astype(int)
    holiday_labels = raw["holiday"].fillna("").str.strip()
    holiday_dates = raw.index[~holiday_labels.isin(["", "None"])].normalize().unique()
    table = hourly.join(weather)
    table["is_holiday"] = table.index.normalize().isin(holiday_dates).astype(int)
    return table



def load_hourly(path=RAW):
    table = build_hourly_table(path)
    times = table.index.to_numpy(dtype="datetime64[h]")
    volume = table["traffic_volume"].to_numpy(dtype=np.float32)
    return times, volume, calendar_features(times)[0]



def export_hourly_table(path=RAW, output=PROCESSED):
    table = build_hourly_table(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index_label="date_time")



def history_covariates(hourly, times, metadata):
    calendar = calendar_features(times)[0]
    numeric = hourly[NUMERIC_WEATHER]
    stats = metadata["weather_stats"]
    filled_weather = numeric.fillna(stats["median"])
    scaled_weather = (filled_weather - pd.Series(stats["mean"])) / pd.Series(stats["scale"])
    flags = hourly.reindex(columns=metadata["weather_flags"], fill_value=0).copy()
    flags["weather_main_missing"] = flags["weather_main_missing"].fillna(1)
    return np.column_stack((calendar, hourly["is_holiday"].fillna(0), scaled_weather,
                            numeric.isna(), flags.fillna(0))).astype("float32")



def prepare():
    if not PROCESSED.exists():
        export_hourly_table()
    hourly = pd.read_csv(PROCESSED, parse_dates=["date_time"])
    times = hourly["date_time"].to_numpy(dtype="datetime64[h]")
    volume = hourly["traffic_volume"].to_numpy(dtype=np.float32)
    _, weekdays, hours = calendar_features(times)
    train_mask = (times < VALIDATION_START) & np.isfinite(volume)
    train_volume = volume[train_mask]
    mean, scale = float(train_volume.mean()), float(train_volume.std())
    fallback_volume = np.median(train_volume)
    profile = np.empty((7, 24))
    for day in range(7):
        for hour in range(24):
            values = volume[train_mask & (weekdays == day) & (hours == hour)]
            if not len(values):
                values = volume[train_mask & ((weekdays >= 5) == (day >= 5)) & (hours == hour)]
            profile[day, hour] = np.median(values) if len(values) else fallback_volume
    metadata = dict(mean=mean, scale=scale, profile=profile.tolist(),
                    validation_start=str(VALIDATION_START), test_start=str(TEST_START))
    observed = hourly.loc[times < VALIDATION_START, NUMERIC_WEATHER]
    metadata["weather_stats"] = dict(median=observed.median().to_dict(),
                                     mean=observed.mean().to_dict(),
                                     scale=observed.std(ddof=0).replace(0, 1).to_dict())
    metadata["weather_flags"] = sorted(col for col in hourly if col.startswith("weather_"))
    metadata["features"] = (["volume", "missing"] + CALENDAR_COLUMNS + NUMERIC_WEATHER
                            + [col + "_missing" for col in NUMERIC_WEATHER] + metadata["weather_flags"])
    metadata["decoder_features"] = CALENDAR_COLUMNS
    covariates = history_covariates(hourly, times, metadata)
    return times, volume, covariates, metadata



def window_indices(times, start, stop, lookback=LOOKBACK):
    # All five labels must belong to [start, stop). History may precede start.
    origins = np.arange(max(start, lookback), stop - HORIZON + 1)
    first = origins - lookback
    last = origins + HORIZON - 1
    span = np.timedelta64(lookback + HORIZON - 1, "h")
    origins = origins[times[last] - times[first] == span]
    history = origins[:, None] + np.arange(-lookback, 0)
    future = origins[:, None] + np.arange(HORIZON)
    return history, future



def encode_history(history, calendar, times, metadata, method):
    missing = ~np.isfinite(history)
    filled = history.copy()
    rows, columns = np.where(missing)
    _, weekdays, hours = calendar_features(times.reshape(-1))
    profile = np.asarray(metadata["profile"])
    replacements = profile[weekdays, hours].reshape(history.shape)
    filled[missing] = replacements[missing]
    if method == "hybrid":
        interior = (columns > 0) & (columns < history.shape[1] - 1)
        sample_rows, missing_hours = rows[interior], columns[interior]
        left = history[sample_rows, missing_hours - 1]
        right = history[sample_rows, missing_hours + 1]
        filled[sample_rows, missing_hours] = (left + right) / 2
    scaled = (filled - metadata["mean"]) / metadata["scale"]
    return np.concatenate((scaled[..., None], missing[..., None], calendar), axis=-1).astype("float32")



def make_split(times, volume, calendar, metadata, start, stop, method, lookback=LOOKBACK):
    past, future = window_indices(times, start, stop, lookback)
    missing_counts = (~np.isfinite(volume[past])).sum(axis=1)
    missing_limit = 0 if method == "complete" else 1
    input_valid = missing_counts <= missing_limit
    labels_valid = np.isfinite(volume[future]).all(axis=1)
    valid_windows = input_valid & labels_valid
    coverage = dict(candidates=len(past), predictable=int(input_valid.sum()),
                    evaluable=int(valid_windows.sum()))
    past, future = past[valid_windows], future[valid_windows]
    history = volume[past]
    missing = ~np.isfinite(history)
    groups = np.full(len(past), "complete", dtype="<U10")
    groups[missing.any(axis=1)] = "interior"
    groups[missing[:, 0]] = "first"
    groups[missing[:, -1]] = "last"
    encoded = encode_history(history, calendar[past], times[past], metadata, method)
    decoder_width = len(metadata.get("decoder_features", CALENDAR_COLUMNS[:4]))
    inputs = (encoded, calendar[future, :decoder_width])
    return inputs, volume[future], future, groups, coverage



if __name__ == "__main__":
    export_hourly_table()
    print(PROCESSED)
