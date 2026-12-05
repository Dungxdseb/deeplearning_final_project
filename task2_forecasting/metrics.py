import numpy as np


def scores(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    error = actual - predicted
    squared_error = np.square(error)
    variation = np.square(actual - actual.mean()).sum()
    efficiency = 1 - squared_error.sum() / variation if variation else None
    return {
        "R2": efficiency,
        "NSE": efficiency,
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt(squared_error.mean()),
    }
