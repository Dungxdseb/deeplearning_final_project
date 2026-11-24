import csv
from datetime import datetime
from pathlib import Path

import numpy as np

TASK_DIR = Path(__file__).resolve().parent
RAW = TASK_DIR / Path("data/raw/Metro_Interstate_Traffic_Volume.csv")
LOOKBACK = 24
HORIZON = 5


def load_hourly(path=RAW):
    hourly = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            stamp = datetime.fromisoformat(row["date_time"])
            volume = int(row["traffic_volume"])
            if volume < 0 or stamp.minute or stamp.second or stamp.microsecond:
                raise ValueError(f"Invalid hourly observation at {stamp}")
            if hourly.setdefault(stamp, volume) != volume:
                raise ValueError(f"Conflicting traffic volumes at {stamp}")
    times = sorted(hourly)
    volume = np.array([hourly[t] for t in times], dtype=np.float32)
    angles = np.array([[t.hour / 24, t.weekday() / 7] for t in times]) * (2 * np.pi)
    calendar = np.column_stack((np.sin(angles), np.cos(angles))).astype("float32")
    return np.array(times, dtype="datetime64[h]"), volume, calendar


def window_indices(times, start, stop):
    # All five labels must belong to [start, stop). History may precede start.
    origins = np.arange(max(start, LOOKBACK), stop - HORIZON + 1)
    first = origins - LOOKBACK
    last = origins + HORIZON - 1
    span = np.timedelta64(LOOKBACK + HORIZON - 1, "h")
    origins = origins[times[last] - times[first] == span]
    history = origins[:, None] + np.arange(-LOOKBACK, 0)
    future = origins[:, None] + np.arange(HORIZON)
    return history, future

