"""Du bao nam gio tiep theo sau moc cuoi trong CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
from tensorflow import keras
from .preprocessing import (
    LOOKBACK, HORIZON, calendar_features, encode_history,
    build_hourly_table, history_covariates, encode_categories,
)


def main():
    # Khong nhan tham so truc tiep; doc --model-dir, --csv va --holiday-date tu dong lenh.
    # Nhan duong dan model, CSV va ngay le tuong lai da biet neu co.
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--holiday-date", action="append", default=[], metavar="YYYY-MM-DD",
                        help="Known holiday date in the forecast horizon (repeatable)")
    args = parser.parse_args()
    # Dung lai thong ke va danh sach thoi tiet tu train, khong hoc lai tren CSV moi.
    metadata = json.loads((args.model_dir / "preprocessing.json").read_text(encoding="utf-8"))
    hourly = build_hourly_table(args.csv)
    hourly = encode_categories(hourly, metadata["weather_flags"])
    # Lay 24 gio cuoi, dien profile va tao cac dac trung lich su cho encoder.
    origin = hourly.index[-1].to_datetime64().astype("datetime64[h]") + np.timedelta64(1, "h")
    history_times = origin + np.arange(-LOOKBACK, 0).astype("timedelta64[h]")
    history_table = hourly.reindex(history_times)
    history = history_table["traffic_volume"].to_numpy(dtype="float32")
    calendar = history_covariates(history_table, history_times, metadata)
    encoded = encode_history(history[None], calendar[None], history_times[None],
                             metadata)
    # Tao lich cho nam gio tuong lai; khong su dung so do thoi tiet tuong lai.
    future = origin + np.arange(HORIZON).astype("timedelta64[h]")
    future_calendar, _, _ = calendar_features(future)
    holidays = set(hourly.index[hourly["is_holiday"] == 1].strftime("%Y-%m-%d"))
    holidays.update(args.holiday_date)
    flags = [str(day) in holidays for day in future.astype("datetime64[D]")]
    future_calendar = np.column_stack((future_calendar, flags)).astype("float32")
    # Chay model, hoan nguyen luu luong va chan du bao am truoc khi in JSON.
    model = keras.models.load_model(args.model_dir / "model.keras")
    forecast = model.predict((encoded, future_calendar[None]), verbose=0)[0]
    forecast = np.maximum(forecast * metadata["scale"] + metadata["mean"], 0.0)
    results = [dict(time=str(time), traffic_volume=float(volume))
               for time, volume in zip(future, forecast)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
