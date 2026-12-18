"""Regression, scoring and interval metrics.

Sign convention everywhere: ``error = predicted - true``. A positive error means the model
overestimates the remaining life (late maintenance, the more dangerous mistake).
"""

import numpy as np


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred, float) - np.asarray(y_true, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_pred, float) - np.asarray(y_true, float)) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 score, summed over predictions (lower is better).

    ``exp(-d/13) - 1`` for early predictions (d < 0), ``exp(d/10) - 1`` for late ones.
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))))


def picp(y_true, lower, upper) -> float:
    """Prediction Interval Coverage Probability."""
    y = np.asarray(y_true, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def mpiw(lower, upper) -> float:
    """Mean Prediction Interval Width."""
    return float(np.mean(np.asarray(upper, float) - np.asarray(lower, float)))


def regression_report(y_true, y_pred) -> dict[str, float]:
    score = nasa_score(y_true, y_pred)
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "nasa_score": score,
        "nasa_per_100": 100 * score / len(np.asarray(y_true)),
    }
