"""Build any project model from the configuration selected on training data."""

import json

from aeroguard.config import RESULTS_DIR, RUL_CAP, WINDOW
from aeroguard.models import RULModel
from aeroguard.models.zoo import make_estimator

MODEL_NAMES = ("mean_baseline", "linear", "random_forest", "xgboost", "svr", "lstm")


def selected_config(name: str) -> dict:
    if name == "mean_baseline":
        return {"params": {}, "cap": RUL_CAP, "feature_set": "raw", "top_k": None}
    config = json.loads((RESULTS_DIR / f"selected_{name}.json").read_text())
    config.pop("cv_rmse", None)
    return config


def build_model(name: str, config: dict | None = None, n_conditions: int = 1):
    config = selected_config(name) if config is None else config
    if name == "lstm":
        from aeroguard.models.sequence import LSTMRULModel  # imports torch only when needed

        return LSTMRULModel(n_conditions=n_conditions, **config)
    return RULModel(
        make_estimator(name, config["params"]),
        feature_set=config["feature_set"],
        cap=config["cap"],
        n_conditions=n_conditions,
        window=WINDOW,
        top_k=config["top_k"],
    )
