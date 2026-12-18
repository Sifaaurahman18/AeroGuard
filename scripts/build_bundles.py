"""E17: build the deployable bundle of one operating regime.

    python scripts/build_bundles.py <regime>              # single_condition or multi_condition
    python scripts/build_bundles.py <regime> --calibrate  # refit only the interval of a bundle

The deployed model is a 5-seed LSTM ensemble trained on all training engines of the regime
(pooled subsets), because users do not know the fault mode of their engine. Conformal intervals
come from the pooled out-of-fold predictions of seeds 42 and 1 (run_regimes.py), at all
truncation points. Official test sets are evaluated for reporting only.

The asymmetric interval replaced the symmetric one after the test breakdown of the first bundles
showed that intervals calibrated on RUL <= 150 missed long-RUL engines; see docs/experiments.md.
"""

import platform
import sys
from datetime import date
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from aeroguard import __version__
from aeroguard.config import DATA_DIR, DEPLOYED_MODELS_DIR, EVAL_HORIZON, MODELS_DIR, RESULTS_DIR
from aeroguard.data import load_rul, load_trajectories
from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.conformal import AsymmetricConformalInterval
from aeroguard.evaluation.metrics import mpiw, picp, regression_report
from aeroguard.factory import selected_config
from aeroguard.inference import DISCLAIMER, EARLY_LIFE
from aeroguard.inference.portable import export_bundle
from aeroguard.models import EnsembleRULModel
from aeroguard.models.sequence import LSTMRULModel
from aeroguard.regimes import N_REGIME_CONDITIONS, REGIMES, pooled_training_data
from aeroguard.tracking import record

SEEDS = (42, 1, 2, 3, 4)
CALIBRATION_SEEDS = (42, 1)
ALPHA = 0.1


def out_of_fold(regime: str) -> pd.DataFrame:
    """Average the out-of-fold predictions of the calibration seeds, cut by cut."""
    key = ["unit_id", "cycle", "rul", "subset"]
    frames = [
        pd.read_csv(RESULTS_DIR / "final" / f"oof_{regime}_pooled_seed{s}.csv")
        for s in CALIBRATION_SEEDS
    ]
    for frame in frames[1:]:
        if not frame[key].equals(frames[0][key]):
            raise ValueError("out-of-fold files are not aligned")
    prediction = np.mean([f["prediction"].to_numpy() for f in frames], axis=0)
    return frames[0][key].assign(prediction=prediction)


def held_out_coverage(oof: pd.DataFrame, seed: int = 0) -> dict[str, float]:
    """Calibrate on half of the engines, measure coverage on the other half (training data)."""
    units = oof["unit_id"].unique()
    rng = np.random.default_rng(seed)
    calibration = oof["unit_id"].isin(rng.choice(units, len(units) // 2, replace=False))
    interval = AsymmetricConformalInterval(ALPHA).fit(
        oof.loc[calibration, "rul"], oof.loc[calibration, "prediction"]
    )
    held = oof[~calibration]
    lower, upper = interval.predict(held["prediction"])
    return {"cv_picp": picp(held["rul"], lower, upper), "cv_mpiw": mpiw(lower, upper)}


def main(regime: str, calibrate_only: bool = False) -> None:
    torch.set_num_threads(1)
    config = selected_config("lstm")
    n_conditions = N_REGIME_CONDITIONS[regime]
    train = pooled_training_data(regime)

    oof = out_of_fold(regime)
    interval = AsymmetricConformalInterval(ALPHA).fit(oof["rul"], oof["prediction"])
    interval_check = held_out_coverage(oof)
    near = oof[oof["rul"] <= EVAL_HORIZON]
    cv = {s: regression_report(p["rul"], p["prediction"]) for s, p in near.groupby("subset")}

    path = MODELS_DIR / f"aeroguard_{regime}.joblib"
    if calibrate_only:
        model = joblib.load(path)["model"]
        train_seconds = float("nan")
    else:
        start = perf_counter()
        members = [LSTMRULModel(n_conditions=n_conditions, seed=s, **config) for s in SEEDS]
        model = EnsembleRULModel(members).fit(train)
        train_seconds = perf_counter() - start

    rows, test = [], {}
    for subset in REGIMES[regime]:
        frame = load_trajectories(DATA_DIR / f"test_{subset}.txt")
        prediction = model.predict_last(frame)
        truth = load_rul(DATA_DIR / f"RUL_{subset}.txt").loc[prediction.index]
        lower, upper = interval.predict(prediction.to_numpy())
        metrics = regression_report(truth, prediction)
        coverage = {
            "test_picp": picp(truth, lower, upper),
            "test_mpiw": mpiw(lower, upper),
            **interval_check,
        }
        test[subset] = {k: round(v, 3) for k, v in {**metrics, **coverage}.items()}
        rows.append(
            {
                "run": f"{regime} on {subset}",
                "regime": regime,
                "subset": subset,
                **{f"cv_{k}": v for k, v in cv[subset].items()},
                **{f"test_{k}": v for k, v in metrics.items()},
                **coverage,
                "train_seconds": train_seconds,
            }
        )
        print(
            f"{rows[-1]['run']:35s} cv_rmse={cv[subset]['rmse']:.2f} "
            f"test_rmse={metrics['rmse']:.2f} test_picp={coverage['test_picp']:.2f} "
            f"cv_picp={coverage['cv_picp']:.2f}",
            flush=True,
        )
    record(f"e17_deploy_{regime}", rows)

    bundle = {
        "model": model,
        "interval": interval,
        "sensor_range": train[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        "metadata": {
            "name": f"aeroguard_{regime}",
            "version": __version__,
            "created": date.today().isoformat(),
            "regime": regime,
            "trained_on": [f"C-MAPSS train_{s}" for s in REGIMES[regime]],
            "model": f"LSTM ensemble ({len(SEEDS)} seeds)",
            "config": config,
            "seeds": list(SEEDS),
            "interval_nominal_coverage": 1 - ALPHA,
            "interval_method": "asymmetric split conformal, 3 predicted-RUL bins",
            "interval_held_out_engines": {k: round(v, 3) for k, v in interval_check.items()},
            "early_life_threshold": EARLY_LIFE,
            "cv": {s: {k: round(v, 3) for k, v in m.items()} for s, m in cv.items()},
            "official_test": test,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "scikit-learn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "disclaimer": DISCLAIMER,
        },
    }
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    portable = export_bundle(bundle, DEPLOYED_MODELS_DIR / regime)
    print(f"wrote {path} and {portable} (trained in {train_seconds:.0f}s)")


if __name__ == "__main__":
    main(sys.argv[1], calibrate_only="--calibrate" in sys.argv)
