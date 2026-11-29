"""Forecast five hours after the latest timestamp in the supplied CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
from tensorflow import keras
from .preprocessing import load_hourly, LOOKBACK
from .preprocessing import calendar_features, encode_history, build_hourly_table, history_covariates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--holiday-date", action="append", default=[], metavar="YYYY-MM-DD",
                        help="Known holiday date in the forecast horizon (repeatable)")
    args = parser.parse_args()
    metadata = json.loads((args.model_dir / "preprocessing.json").read_text())
    observed_times, observed_volume, _ = load_hourly(args.csv)
    origin = observed_times[-1] + np.timedelta64(1, "h")
    lookback = metadata.get("lookback", LOOKBACK)
    history_times = origin + np.arange(-lookback, 0).astype("timedelta64[h]")
    history = np.full(lookback, np.nan, dtype="float32")
    selected = observed_times >= history_times[0]
    history[np.searchsorted(history_times, observed_times[selected])] = observed_volume[selected]
    calendar, _, _ = calendar_features(history_times)
    if "weather_stats" in metadata:
        hourly = build_hourly_table(args.csv)
        calendar = history_covariates(hourly.reindex(history_times), history_times, metadata)
    encoded = encode_history(history[None], calendar[None], history_times[None],
                             metadata, metadata["method"])
    future = origin + np.arange(5).astype("timedelta64[h]")
    future_calendar, _, _ = calendar_features(future)
    if "weather_stats" in metadata:
        holidays = set(hourly.index[hourly["is_holiday"] == 1].strftime("%Y-%m-%d"))
        holidays.update(args.holiday_date)
        flags = [str(day) in holidays for day in future.astype("datetime64[D]")]
        future_calendar = np.column_stack((future_calendar, flags)).astype("float32")
    model = keras.models.load_model(args.model_dir / "model.keras")
    forecast = model.predict((encoded, future_calendar[None]), verbose=0)[0]
    forecast = forecast * metadata["scale"] + metadata["mean"]
    print(json.dumps([dict(time=str(t), traffic_volume=float(v))
                      for t, v in zip(future, forecast)], indent=2))


if __name__ == "__main__":
    main()
