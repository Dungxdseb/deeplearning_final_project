import numpy as np


def scores(actual, predicted):
    # actual, predicted: mang nhan that va du bao cung kich thuoc, tren thang xe/gio.
    # Tinh sai so tren thang xe/gio; R2 va NSE dung cung cong thuc 1 - SSE/SST.
    actual = np.asarray(actual, dtype=np.float64)
    error = actual - predicted
    squared_error = np.square(error)
    variation = np.square(actual - actual.mean()).sum()
    efficiency = 1 - squared_error.sum() / variation if variation else None
    # MAE va RMSE cung don vi xe/gio; R2 va NSE khong co don vi.
    # Nhan khong co bien thien thi R2 va NSE khong xac dinh, tra ve None.
    return {
        "R2": efficiency,
        "NSE": efficiency,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(squared_error.mean()),
    }
