"""Per-operating-condition standardization of sensor readings."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from aeroguard.data.loader import SENSOR_COLUMNS, SETTING_COLUMNS


class ConditionNormalizer:
    """Cluster operating settings, then z-score every sensor within its cluster.

    With one condition this is ordinary standardization. All statistics come from ``fit``,
    so they never depend on the data being transformed.
    """

    def __init__(self, n_conditions: int = 1, seed: int = 42) -> None:
        self.n_conditions = n_conditions
        self.seed = seed

    def _labels(self, frame: pd.DataFrame) -> np.ndarray:
        if self.n_conditions == 1:
            return np.zeros(len(frame), dtype=int)
        settings = frame[list(SETTING_COLUMNS)].to_numpy(dtype=float)
        if not hasattr(self, "centers_"):  # fitted before centers_ existed
            return self.kmeans_.predict(settings)
        # Nearest cluster centre, exactly what KMeans.predict computes.
        distances = ((settings[:, None, :] - self.centers_[None, :, :]) ** 2).sum(axis=2)
        return distances.argmin(axis=1)

    def fit(self, frame: pd.DataFrame) -> "ConditionNormalizer":
        if self.n_conditions > 1:
            self.kmeans_ = KMeans(self.n_conditions, n_init=10, random_state=self.seed)
            self.kmeans_.fit(frame[list(SETTING_COLUMNS)].to_numpy(dtype=float))
            self.centers_ = self.kmeans_.cluster_centers_
        labels = self._labels(frame)
        values = frame[list(SENSOR_COLUMNS)].to_numpy(dtype=float)
        self.mean_ = np.zeros((self.n_conditions, values.shape[1]))
        self.scale_ = np.zeros_like(self.mean_)
        for k in range(self.n_conditions):
            group = values[labels == k]
            self.mean_[k] = group.mean(axis=0)
            std = group.std(axis=0)
            # A sensor that is constant within a condition carries no signal: map it to zero.
            self.scale_[k] = np.where(std > 1e-8 * (np.abs(self.mean_[k]) + 1), std, np.inf)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        labels = self._labels(frame)
        values = frame[list(SENSOR_COLUMNS)].to_numpy(dtype=float)
        scaled = (values - self.mean_[labels]) / self.scale_[labels]
        out = frame.astype({c: float for c in SENSOR_COLUMNS})
        out[list(SENSOR_COLUMNS)] = scaled
        return out
