"""Estimator definitions shared by all experiments."""

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from xgboost import XGBRegressor

from aeroguard.config import SEED


class SubsampledSVR(RegressorMixin, BaseEstimator):
    """RBF SVR trained on every ``step``-th row, because kernel SVR scales poorly with rows."""

    def __init__(self, C: float = 10.0, epsilon: float = 5.0, gamma="scale", step: int = 4):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.step = step

    def fit(self, X, y):
        self.model_ = SVR(C=self.C, epsilon=self.epsilon, gamma=self.gamma, cache_size=500)
        self.model_.fit(X[:: self.step], y[:: self.step])
        return self

    def predict(self, X):
        return self.model_.predict(X)


DEFAULTS: dict[str, dict] = {
    "mean_baseline": {},
    "linear": {},
    "random_forest": {"n_estimators": 100, "min_samples_leaf": 5, "max_features": 0.5},
    "xgboost": {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8},
    "svr": {"C": 10.0, "epsilon": 5.0, "gamma": "scale", "step": 4},
}


def make_estimator(name: str, params: dict | None = None):
    params = {**DEFAULTS[name], **(params or {})}
    if name == "mean_baseline":
        return DummyRegressor()
    if name == "linear":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(random_state=SEED, n_jobs=1, **params)
    if name == "xgboost":
        return XGBRegressor(random_state=SEED, n_jobs=1, **params)
    return SubsampledSVR(**params)
