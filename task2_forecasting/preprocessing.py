"""Chuan bi du lieu theo gio va dau vao model bang thong ke tu train."""
from pathlib import Path

import numpy as np
import pandas as pd

# Cau hinh duong dan, cua so 24 gio va moc chia tap theo thoi gian.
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
    # times: mang moc thoi gian datetime64[h], moi phan tu tuong ung mot gio.
    # Ma hoa gio va thu theo chu ky de giu quan he giua cuoi va dau chu ky.
    hours = times.astype("int64") % 24
    weekdays = (times.astype("datetime64[D]").astype("int64") + 3) % 7
    angles = np.column_stack((hours / 24, weekdays / 7)) * (2 * np.pi)
    return np.column_stack((np.sin(angles), np.cos(angles))).astype("float32"), weekdays, hours


def build_hourly_table(path=RAW):
    # path: duong dan CSV goc can gom thanh bang du lieu theo gio.
    # Doc CSV, chuyen kieu du lieu va gom luu luong trung moc thoi gian.
    raw = pd.read_csv(path, keep_default_na=False, na_values=[""])
    raw["date_time"] = pd.to_datetime(
        raw["date_time"].astype("string").str.strip(),
        format="mixed", dayfirst=False, errors="coerce")
    raw["traffic_volume"] = pd.to_numeric(raw["traffic_volume"], errors="coerce")
    raw = raw.set_index("date_time")
    grouped = raw.groupby(level=0)
    hourly = grouped["traffic_volume"].first().to_frame()
    # Loai so do thoi tiet bat hop le, lay trung vi cung gio va bo sung gio thieu.
    numeric = raw[NUMERIC_WEATHER].copy()
    numeric["temp"] = numeric["temp"].where(numeric["temp"] > 0)
    numeric["rain_1h"] = numeric["rain_1h"].where(
        (numeric["rain_1h"] >= 0) & (numeric["rain_1h"] != 9831.3))
    numeric["snow_1h"] = numeric["snow_1h"].where(numeric["snow_1h"] >= 0)
    numeric["clouds_all"] = numeric["clouds_all"].where(numeric["clouds_all"].between(0, 100))
    hourly = hourly.join(numeric.groupby(level=0).median()).asfreq("h")
    # Giu cac nhan cung gio; chi ma hoa sau khi chia train, validation va test.
    for column in ("weather_main", "holiday"):
        labels = raw[column].fillna("").str.strip()
        labels = labels.mask(labels.eq("None"), "")
        hourly[column] = labels.groupby(level=0).agg(
            lambda values: "|".join(sorted(set(values) - {""})))
    return hourly


def encode_categories(hourly, weather_flags):
    # hourly: bang theo gio cua tap dang xu ly, co index thoi gian va nhan weather_main, holiday.
    # weather_flags: danh sach cot thoi tiet da xac dinh tu train, gom ca co thieu.
    # Ma hoa multi-hot theo danh sach thoi tiet da xac dinh tu train.
    hourly = hourly.copy()
    weather_labels = hourly["weather_main"].fillna("").str.split("|")
    weather_columns = [col for col in weather_flags if col != "weather_main_missing"]
    for column in weather_columns:
        label = column.removeprefix("weather_")
        hourly[column] = weather_labels.map(lambda labels: label in labels).astype(int)
    # Gio khong co nhan thuoc danh sach train duoc danh dau thieu thoi tiet.
    hourly["weather_main_missing"] = hourly[weather_columns].sum(axis=1).eq(0).astype(int)
    # Lan co ngay le cho cac gio cung ngay trong pham vi tap dang xu ly.
    holiday_dates = hourly.index[hourly["holiday"].fillna("").ne("")].normalize().unique()
    hourly["is_holiday"] = hourly.index.normalize().isin(holiday_dates).astype(int)
    return hourly


def export_hourly_table(path=RAW, output=PROCESSED):
    # path: duong dan CSV goc; output: doi tuong Path chi vi tri luu CSV processed.
    # Luu bang theo gio, van giu o thieu de xu ly khi tao dau vao model.
    table = build_hourly_table(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index_label="date_time")


def history_covariates(hourly, times, metadata):
    # hourly: bang theo gio da ma hoa thoi tiet va ngay le, so do thoi tiet co the con thieu.
    # times: mang datetime64[h] cung thu tu voi hourly.
    # metadata: thong ke thoi tiet va danh sach cot da hoc tu train.
    # Dien va chuan hoa thoi tiet bang thong ke train, giu co nhan biet o thieu.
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
    # Khong nhan tham so; doc PROCESSED hoac tao tu RAW neu chua co.
    # Doc bang processed va chia ba tap theo thu tu thoi gian.
    if not PROCESSED.exists():
        export_hourly_table()
    hourly = pd.read_csv(PROCESSED, parse_dates=["date_time"])
    hourly = hourly.set_index("date_time")
    times = hourly.index.to_numpy(dtype="datetime64[h]")
    train_end, val_end = np.searchsorted(times, [VALIDATION_START, TEST_START])
    train_table = hourly.iloc[:train_end]
    val_table = hourly.iloc[train_end:val_end]
    test_table = hourly.iloc[val_end:]
    # Chi lay danh sach nhan tu train, sau do ap dung cung so cot cho ba tap.
    train_categories = set(train_table["weather_main"].dropna().str.split("|").explode()) - {""}
    weather_flags = sorted(["weather_" + label for label in train_categories]
                           + ["weather_main_missing"])
    hourly = pd.concat([encode_categories(split, weather_flags)
                        for split in (train_table, val_table, test_table)])
    # Tao profile trung vi theo thu va gio tu cac so do luu luong that cua train.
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
            # Nhom rong dung ngay thuong/cuoi tuan cung gio, sau do trung vi toan train.
            if not len(values):
                values = volume[train_mask & ((weekdays >= 5) == (day >= 5)) & (hours == hour)]
            profile[day, hour] = np.median(values) if len(values) else fallback_volume
    # Luu thong ke va thu tu dac trung de validation, test va predict dung lai.
    metadata = dict(mean=mean, scale=scale, profile=profile.tolist(),
                    validation_start=str(VALIDATION_START), test_start=str(TEST_START))
    observed = hourly.loc[times < VALIDATION_START, NUMERIC_WEATHER]
    metadata["weather_stats"] = dict(median=observed.median().to_dict(),
                                     mean=observed.mean().to_dict(),
                                     scale=observed.std(ddof=0).replace(0, 1).to_dict())
    metadata["weather_flags"] = weather_flags
    metadata["features"] = (["volume", "missing"] + CALENDAR_COLUMNS + NUMERIC_WEATHER
                            + [col + "_missing" for col in NUMERIC_WEATHER] + metadata["weather_flags"])
    metadata["decoder_features"] = CALENDAR_COLUMNS
    covariates = history_covariates(hourly, times, metadata)
    return times, volume, covariates, metadata


def encode_history(history, calendar, times, metadata):
    # history: mang luu luong (so cua so, 24), co the chua gia tri thieu.
    # calendar: mang dac trung bo tro (so cua so, 24, so dac trung), gom lich va thoi tiet.
    # times: mang moc thoi gian (so cua so, 24), khop voi history.
    # metadata: profile thu-gio, trung binh va do lech chuan luu luong tu train.
    # Dien luu luong thieu bang profile, chuan hoa va ghep co thieu vao dau vao.
    missing = ~np.isfinite(history)
    filled = history.copy()
    _, weekdays, hours = calendar_features(times.reshape(-1))
    profile = np.asarray(metadata["profile"])
    replacements = profile[weekdays, hours].reshape(history.shape)
    filled[missing] = replacements[missing]
    scaled = (filled - metadata["mean"]) / metadata["scale"]
    return np.concatenate((scaled[..., None], missing[..., None], calendar), axis=-1).astype("float32")


def make_split(times, volume, calendar, metadata, start, stop):
    # times, volume: mang thoi gian va luu luong theo gio cua toan bo du lieu.
    # calendar: mang dac trung bo tro theo gio, cung thu tu voi times.
    # metadata: thong ke train va thu tu dac trung dung de tao dau vao model.
    # start, stop: vi tri bat dau va ket thuc tap nhan; lay start, khong lay stop.
    # Truot tung gio; ca nam nhan phai nam trong tap, lich su co the thuoc tap truoc.
    origins = np.arange(max(start, LOOKBACK), stop - HORIZON + 1)
    past = origins[:, None] + np.arange(-LOOKBACK, 0)
    future = origins[:, None] + np.arange(HORIZON)
    # Chi giu lich su thieu toi da mot gio va nam nhan du bao deu co so do that.
    missing_counts = (~np.isfinite(volume[past])).sum(axis=1)
    input_valid = missing_counts <= 1
    labels_valid = np.isfinite(volume[future]).all(axis=1)
    valid_windows = input_valid & labels_valid
    coverage = dict(candidates=len(past), predictable=int(input_valid.sum()),
                    evaluable=int(valid_windows.sum()))
    # Tao dau vao encoder tu lich su va decoder tu lich cua nam gio tuong lai.
    past, future = past[valid_windows], future[valid_windows]
    history = volume[past]
    encoded = encode_history(history, calendar[past], times[past], metadata)
    decoder_width = len(metadata["decoder_features"])
    inputs = (encoded, calendar[future, :decoder_width])
    return inputs, volume[future], coverage


if __name__ == "__main__":
    export_hourly_table()
