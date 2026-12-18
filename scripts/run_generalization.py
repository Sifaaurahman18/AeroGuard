"""E13: subsets FD002-FD004, cross-subset transfer and E15 robustness of the final model.

    python scripts/run_generalization.py transfer <source subset>
    python scripts/run_generalization.py ablation     # condition normalization on FD002
    python scripts/run_generalization.py robustness

The model and its configuration come from FD001 cross-validation; nothing is re-tuned.
"""

import sys

import pandas as pd

from aeroguard.config import DATA_DIR, MODELS_DIR, N_CONDITIONS, RESULTS_DIR, SEED
from aeroguard.data import SUBSETS, load_rul, load_trajectories
from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.metrics import regression_report
from aeroguard.evaluation.validation import cross_validate
from aeroguard.factory import build_model
from aeroguard.features import ConditionNormalizer
from aeroguard.tracking import record


def final_model_name() -> str:
    table = pd.read_csv(RESULTS_DIR / "e14_final_evaluation.csv")
    return table.loc[table["cv_rmse"].idxmin(), "model"]


def read(split: str, subset: str) -> pd.DataFrame:
    return load_trajectories(DATA_DIR / f"{split}_{subset}.txt")


def score(model, subset: str) -> dict:
    prediction = model.predict_last(read("test", subset))
    truth = load_rul(DATA_DIR / f"RUL_{subset}.txt").loc[prediction.index]
    return regression_report(truth, prediction)


def transfer(source: str) -> None:
    name = final_model_name()
    model = build_model(name, n_conditions=N_CONDITIONS[source]).fit(read("train", source))
    source_normalizer = model.normalizer_
    rows = []
    for target in SUBSETS:
        variants = {"source_statistics": source_normalizer}
        if target != source:
            # Unsupervised adaptation: sensor statistics of the target fleet, no RUL labels.
            variants["target_statistics"] = ConditionNormalizer(N_CONDITIONS[target], SEED).fit(
                read("train", target)
            )
        for variant, normalizer in variants.items():
            model.normalizer_ = normalizer
            row = {
                "run": f"{source}->{target} {variant}",
                "model": name,
                "source": source,
                "target": target,
                "normalization": variant,
                **score(model, target),
            }
            rows.append(row)
            print(f"{row['run']:45s} rmse={row['rmse']:.2f}", flush=True)
    record(f"e13_transfer_{source}", rows)


def ablation() -> None:
    name = final_model_name()
    train = read("train", "FD002")
    rows = []
    for n_conditions in (1, 6):
        metrics = cross_validate(
            lambda n=n_conditions: build_model(name, n_conditions=n), train, n_jobs=1
        ).metrics
        rows.append({"run": f"FD002 conditions={n_conditions}", "model": name, **metrics})
        print(rows[-1]["run"], f"cv_rmse={metrics['rmse']:.2f}", flush=True)
    record("e13_condition_normalization", rows)


def robustness() -> None:
    """E15: perturb the FD001 test inputs given to the final bundle."""
    import joblib
    import numpy as np

    model = joblib.load(MODELS_DIR / "aeroguard_fd001.joblib")["model"]
    test = read("test", "FD001")
    truth = load_rul(DATA_DIR / "RUL_FD001.txt")
    spread = read("train", "FD001")[list(SENSOR_COLUMNS)].std()
    rng = np.random.default_rng(SEED)

    cases = {"clean": test}
    for level in (0.1, 0.25, 0.5):
        noise = rng.normal(0, 1, (len(test), len(SENSOR_COLUMNS))) * spread.to_numpy() * level
        noisy = test.astype({c: float for c in SENSOR_COLUMNS})
        noisy[list(SENSOR_COLUMNS)] += noise
        cases[f"noise {level} std"] = noisy
    for length in (30, 10, 1):
        cases[f"only last {length} cycles"] = test.groupby("unit_id").tail(length)
    for sensor in ("sensor_4", "sensor_11", "sensor_12"):
        stuck = test[sensor].groupby(test["unit_id"]).transform("first")
        cases[f"{sensor} stuck at first value"] = test.assign(**{sensor: stuck})

    rows = []
    for label, frame in cases.items():
        prediction = model.predict_last(frame)
        metrics = regression_report(truth.loc[prediction.index], prediction)
        rows.append({"run": label, "case": label, **metrics})
        print(f"{label:35s} rmse={metrics['rmse']:.2f}", flush=True)
    record("e15_robustness", rows)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "transfer":
        transfer(sys.argv[2])
    else:
        {"ablation": ablation, "robustness": robustness}[command]()
