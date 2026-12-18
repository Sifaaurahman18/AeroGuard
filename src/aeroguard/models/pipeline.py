"""One object for preprocessing plus estimator, so training and inference cannot diverge."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from aeroguard.features import ConditionNormalizer, add_rul, build_features


class ArrayScaler:
    """Standardization from stored statistics; the portable stand-in for a fitted StandardScaler."""

    def __init__(self, mean: np.ndarray, scale: np.ndarray) -> None:
        self.mean_ = np.asarray(mean, dtype=float)
        self.scale_ = np.asarray(scale, dtype=float)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - self.mean_) / self.scale_


class LastCycleMixin:
    """``predict_last`` for any model with a row-wise ``predict``."""

    def predict_last(self, frame: pd.DataFrame) -> pd.Series:
        """Predicted RUL at the last observed cycle of each engine, indexed by ``unit_id``."""
        frame = frame.reset_index(drop=True)
        predictions = pd.Series(self.predict(frame), name="prediction")
        last = frame.groupby("unit_id")["cycle"].idxmax()
        return pd.Series(predictions.loc[last].to_numpy(), index=last.index, name="prediction")


class RULModel(LastCycleMixin):
    """Condition normalization -> causal features -> column selection -> scaling -> estimator.

    ``top_k`` keeps the features with the highest absolute Spearman correlation with RUL,
    computed on the training engines only.
    """

    def __init__(
        self,
        estimator,
        feature_set: str = "raw",
        cap: int | None = 125,
        n_conditions: int = 1,
        window: int = 30,
        top_k: int | None = None,
        seed: int = 42,
    ) -> None:
        self.estimator = estimator
        self.feature_set = feature_set
        self.cap = cap
        self.n_conditions = n_conditions
        self.window = window
        self.top_k = top_k
        self.seed = seed

    def _new_normalizer(self) -> ConditionNormalizer:
        return ConditionNormalizer(self.n_conditions, self.seed)

    def _new_scaler(self) -> StandardScaler:
        return StandardScaler()

    def _features(self, frame: pd.DataFrame) -> pd.DataFrame:
        normalized = self.normalizer_.transform(frame)
        return build_features(normalized, self.feature_set, self.window)

    def fit(self, frame: pd.DataFrame) -> "RULModel":
        """Fit on complete run-to-failure trajectories."""
        frame = frame.reset_index(drop=True)
        self.normalizer_ = self._new_normalizer().fit(frame)
        features = self._features(frame)
        target = add_rul(frame, self.cap)
        # Drop columns that are constant on the training engines.
        columns = features.columns[features.std() > 1e-8]
        if self.top_k is not None:
            relevance = features[columns].corrwith(target, method="spearman").abs()
            columns = relevance.sort_values(ascending=False).index[: self.top_k]
        self.columns_ = list(columns)
        self.scaler_ = self._new_scaler().fit(features[self.columns_].to_numpy())
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(self.matrix(frame), target.to_numpy())
        return self

    def matrix(self, frame: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(self._features(frame)[self.columns_].to_numpy())

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Predicted RUL for every row (never negative)."""
        frame = frame.reset_index(drop=True)
        return np.clip(self.estimator_.predict(self.matrix(frame)), 0.0, None)


class EnsembleRULModel(LastCycleMixin):
    """Average of several RUL models (e.g. the same LSTM trained with different seeds)."""

    def __init__(self, members: list) -> None:
        self.members = members

    def fit(self, frame: pd.DataFrame) -> "EnsembleRULModel":
        self.members_ = [member.fit(frame) for member in self.members]
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.mean([member.predict(frame) for member in self.members_], axis=0)
