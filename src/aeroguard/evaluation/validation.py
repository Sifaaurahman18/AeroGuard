"""Engine-level cross-validation that mimics the truncated official test set."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

from aeroguard.config import EVAL_HORIZON, MIN_CUT, N_CUTS, N_FOLDS, SEED
from aeroguard.evaluation.metrics import regression_report, rmse
from aeroguard.features import add_rul


def engine_folds(frame: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED):
    """Yield (train_frame, validation_frame) with disjoint engines."""
    splitter = GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for train_idx, val_idx in splitter.split(frame, groups=frame["unit_id"]):
        yield frame.iloc[train_idx], frame.iloc[val_idx]


def sample_cuts(frame: pd.DataFrame, n_cuts: int = N_CUTS, seed: int = SEED) -> pd.DataFrame:
    """Fixed random truncation cycles per engine, independent of the fold assignment."""
    life = frame.groupby("unit_id")["cycle"].max()
    rows = []
    for unit, last in life.items():
        rng = np.random.default_rng([seed, int(unit)])
        for cycle in rng.integers(min(MIN_CUT, last - 1), last, size=n_cuts):
            rows.append((unit, int(cycle)))
    return pd.DataFrame(rows, columns=["unit_id", "cycle"])


@dataclass
class CVResult:
    metrics: dict[str, float]
    cuts: pd.DataFrame  # unit_id, cycle, rul (uncapped), prediction


def _run_fold(make_model, train: pd.DataFrame, val: pd.DataFrame, cuts: pd.DataFrame):
    start = perf_counter()
    model = make_model().fit(train)
    seconds = perf_counter() - start
    scored = val[["unit_id", "cycle"]].assign(rul=add_rul(val), prediction=model.predict(val))
    at_cuts = cuts.merge(scored, on=["unit_id", "cycle"], how="inner")
    return at_cuts, rmse(scored["rul"], scored["prediction"]), seconds


def cross_validate(make_model, frame: pd.DataFrame, n_jobs: int = 4) -> CVResult:
    """Score a model factory with engine-level folds.

    Primary metrics compare predictions at the truncation points with the true, uncapped RUL,
    restricted to cuts within ``EVAL_HORIZON``.
    Because features are causal, a row's prediction equals the prediction on a trajectory
    truncated at that row.
    """
    cuts = sample_cuts(frame)
    folds = Parallel(n_jobs=n_jobs)(
        delayed(_run_fold)(make_model, train, val, cuts) for train, val in engine_folds(frame)
    )
    scored = pd.concat([f[0] for f in folds], ignore_index=True)
    near = scored[scored["rul"] <= EVAL_HORIZON]
    metrics = regression_report(near["rul"], near["prediction"])
    fold_rmse = [
        rmse(
            f[0].loc[f[0]["rul"] <= EVAL_HORIZON, "rul"],
            f[0].loc[f[0]["rul"] <= EVAL_HORIZON, "prediction"],
        )
        for f in folds
    ]
    metrics["rmse_all_cuts"] = rmse(scored["rul"], scored["prediction"])
    metrics["rmse_fold_std"] = float(np.std(fold_rmse))
    metrics["rmse_all_rows"] = float(np.mean([f[1] for f in folds]))
    metrics["fit_seconds"] = float(np.mean([f[2] for f in folds]))
    return CVResult(metrics, scored)
