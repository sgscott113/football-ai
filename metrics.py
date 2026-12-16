"""Point-prediction metrics shared by every model and script."""

import numpy as np
from sklearn.metrics import r2_score


def regression_metrics(actual, predicted):
    """MAE is the primary v1 metric; bias is mean(predicted - actual)"""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "r2": float(r2_score(actual, predicted)),
        "bias": float(error.mean()),
    }
