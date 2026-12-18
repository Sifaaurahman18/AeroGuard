"""E04-E09 on FD001 training engines. The official test set is not read here.

Usage:
    python scripts/run_classical.py baseline            # E04 and E05
    python scripts/run_classical.py search <model>      # E06, E07, E09, E08 for one model
Selection is sequential: E06 tunes, E07 picks the cap, E09 the features, E08 the columns.
``search`` runs single-threaded, so the four models can run side by side.
"""

import json
import sys
from itertools import product

from aeroguard.config import DATA_DIR, RESULTS_DIR, RUL_CAP, WINDOW
from aeroguard.data import load_trajectories
from aeroguard.evaluation.validation import cross_validate
from aeroguard.models import RULModel
from aeroguard.models.zoo import make_estimator
from aeroguard.tracking import record

MODELS = ["linear", "random_forest", "xgboost", "svr"]
GRIDS = {
    "random_forest": {"min_samples_leaf": [5, 30], "max_features": ["sqrt", 0.5]},
    "xgboost": {"max_depth": [2, 3, 5], "learning_rate": [0.02, 0.05], "n_estimators": [200, 500]},
    "svr": {"C": [3.0, 10.0, 50.0], "epsilon": [2.0, 10.0], "gamma": ["scale", 0.02]},
}


def evaluate(train, name: str, config: dict, run: str, n_jobs: int = 4) -> dict:
    def factory():
        return RULModel(
            make_estimator(name, config["params"]),
            feature_set=config["feature_set"],
            cap=config["cap"],
            window=WINDOW,
            top_k=config["top_k"],
        )

    metrics = cross_validate(factory, train, n_jobs).metrics
    print(f"{run:55s} rmse={metrics['rmse']:.2f} mae={metrics['mae']:.2f}", flush=True)
    return {
        "run": run,
        "model": name,
        **{k: config[k] for k in ("cap", "feature_set", "top_k")},
        "params": json.dumps(config["params"]),
        **metrics,
    }


def search(train, name: str) -> None:
    config = {"params": {}, "cap": RUL_CAP, "feature_set": "raw", "top_k": None}
    if name in GRIDS:
        grid = GRIDS[name]
        candidates = [dict(zip(grid, v, strict=True)) for v in product(*grid.values())]
        rows = [
            evaluate(train, name, {**config, "params": p}, f"{name} {p}", n_jobs=1)
            for p in candidates
        ]
        record(f"e06_tuning_{name}", rows)
        config["params"] = candidates[min(range(len(rows)), key=lambda i: rows[i]["rmse"])]

    stages = [
        ("e07_rul_clipping", "cap", [None, 100, 115, 125, 140]),
        ("e09_features", "feature_set", ["raw", "rolling", "trend"]),
        ("e08_sensor_selection", "top_k", [None, 10, 20, 40]),
    ]
    for experiment, key, values in stages:
        rows = [
            evaluate(train, name, {**config, key: v}, f"{name} {key}={v}", n_jobs=1) for v in values
        ]
        record(f"{experiment}_{name}", rows)
        config[key] = values[min(range(len(rows)), key=lambda i: rows[i]["rmse"])]

    cv_rmse = min(row["rmse"] for row in rows)
    path = RESULTS_DIR / f"selected_{name}.json"
    path.write_text(json.dumps({**config, "cv_rmse": cv_rmse}, indent=2))


def main(args: list[str]) -> None:
    train = load_trajectories(DATA_DIR / "train_FD001.txt")
    base = {"params": {}, "cap": RUL_CAP, "feature_set": "raw", "top_k": None}
    if args[0] == "baseline":
        names = ["mean_baseline", "linear"]
        record("e04_baseline", [evaluate(train, n, base, n) for n in names])
        record("e05_model_comparison", [evaluate(train, n, base, n) for n in MODELS])
    else:
        search(train, args[1])


if __name__ == "__main__":
    main(sys.argv[1:])
