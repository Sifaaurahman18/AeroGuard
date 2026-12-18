"""Split/cross-conformal prediction intervals from held-out residuals."""

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample ``(1 - alpha)`` quantile of nonconformity scores."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(rank, n) - 1])


class ConformalInterval:
    """Symmetric intervals ``prediction +/- q``, with ``q`` learned per predicted-RUL bin.

    Binning is used because errors are much smaller near failure than early in life.
    """

    def __init__(self, alpha: float = 0.1, edges: tuple[float, ...] = (50.0, 100.0)) -> None:
        self.alpha = alpha
        self.edges = edges

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray) -> "ConformalInterval":
        residual = np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))
        bins = np.digitize(y_pred, self.edges)
        overall = conformal_quantile(residual, self.alpha)
        self.q_ = np.array(
            [
                conformal_quantile(residual[bins == b], self.alpha)
                if (bins == b).any()
                else overall
                for b in range(len(self.edges) + 1)
            ]
        )
        return self

    def predict(self, y_pred) -> tuple[np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, float)
        q = self.q_[np.digitize(y_pred, self.edges)]
        return np.maximum(y_pred - q, 0.0), y_pred + q


class AsymmetricConformalInterval(ConformalInterval):
    """Separate lower and upper conformal quantiles per predicted-RUL bin (alpha/2 per tail).

    Calibrated on all truncation points, including long remaining lives, so the upper bound
    widens where a clipped model underestimates early-life engines while the lower bound
    stays tight.
    """

    def fit(self, y_true, y_pred) -> "AsymmetricConformalInterval":
        y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
        over, under = y_pred - y_true, y_true - y_pred
        bins = np.digitize(y_pred, self.edges)
        half = self.alpha / 2
        self.q_lower_ = np.array(
            [
                conformal_quantile(over[bins == b] if (bins == b).any() else over, half)
                for b in range(len(self.edges) + 1)
            ]
        )
        self.q_upper_ = np.array(
            [
                conformal_quantile(under[bins == b] if (bins == b).any() else under, half)
                for b in range(len(self.edges) + 1)
            ]
        )
        return self

    def predict(self, y_pred) -> tuple[np.ndarray, np.ndarray]:
        y_pred = np.asarray(y_pred, float)
        bins = np.digitize(y_pred, self.edges)
        lower = np.maximum(y_pred - np.maximum(self.q_lower_[bins], 0.0), 0.0)
        upper = y_pred + np.maximum(self.q_upper_[bins], 0.0)
        return lower, upper
