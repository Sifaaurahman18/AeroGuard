"""E11, E12, E14: final training, official test evaluation, intervals and figures.

    python scripts/run_final.py model <name>   # once per model (can run side by side)
    python scripts/run_final.py report         # after every model has run

The final model is chosen by cross-validation RMSE only. Test scores are reported, never used
to choose anything.
"""

import json
import sys
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aeroguard.config import DATA_DIR, EVAL_HORIZON, FIGURES_DIR, MODELS_DIR, RESULTS_DIR, SEED
from aeroguard.data import load_rul, load_trajectories
from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.conformal import ConformalInterval
from aeroguard.evaluation.metrics import mpiw, picp, regression_report, rmse
from aeroguard.evaluation.validation import cross_validate, engine_folds
from aeroguard.factory import MODEL_NAMES, build_model, selected_config
from aeroguard.tracking import record

FINAL_DIR = RESULTS_DIR / "final"


def load_fd001():
    return (
        load_trajectories(DATA_DIR / "train_FD001.txt"),
        load_trajectories(DATA_DIR / "test_FD001.txt"),
        load_rul(DATA_DIR / "RUL_FD001.txt"),
    )


def run_model(name: str) -> None:
    train, test, truth = load_fd001()
    config = selected_config(name)
    cv = cross_validate(lambda: build_model(name, config), train, n_jobs=1)

    start = perf_counter()
    model = build_model(name, config).fit(train)
    train_seconds = perf_counter() - start
    start = perf_counter()
    prediction = model.predict_last(test)
    predict_seconds = perf_counter() - start

    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"{name}_fd001.joblib"
    joblib.dump(model, path, compress=3)
    cv.cuts.to_csv(FINAL_DIR / f"oof_{name}.csv", index=False)
    pd.DataFrame({"rul": truth, "prediction": prediction}).to_csv(FINAL_DIR / f"test_{name}.csv")

    test_metrics = regression_report(truth.loc[prediction.index], prediction)
    row = {
        "run": name,
        "model": name,
        "config": json.dumps(config),
        "n_features": float(len(getattr(model, "columns_", []))),
        "cv_mae": cv.metrics["mae"],
        "cv_rmse": cv.metrics["rmse"],
        "cv_rmse_fold_std": cv.metrics["rmse_fold_std"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_nasa_score": test_metrics["nasa_score"],
        "train_seconds": train_seconds,
        "predict_seconds_100_engines": predict_seconds,
        "model_size_mb": path.stat().st_size / 1e6,
    }
    (FINAL_DIR / f"{name}.json").write_text(json.dumps(row, indent=2))
    print(name, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)


def near_cuts(name: str) -> pd.DataFrame:
    cuts = pd.read_csv(FINAL_DIR / f"oof_{name}.csv")
    return cuts[cuts["rul"] <= EVAL_HORIZON]


def savefig(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=110)
    plt.close(fig)


def sensor_permutation(name: str, train: pd.DataFrame) -> pd.Series:
    """RMSE increase on unseen engines when one sensor column is shuffled (first fold)."""
    fit_part, val = next(iter(engine_folds(train)))
    val = val.reset_index(drop=True)
    model = build_model(name).fit(fit_part)
    cuts = near_cuts(name).merge(val[["unit_id", "cycle"]].reset_index(), on=["unit_id", "cycle"])
    rows = cuts["index"].to_numpy()
    base = rmse(cuts["rul"], model.predict(val)[rows])
    rng = np.random.default_rng(SEED)
    increase = {}
    for sensor in SENSOR_COLUMNS:
        if val[sensor].nunique() == 1:
            increase[sensor] = 0.0
            continue
        shuffled = val.assign(**{sensor: rng.permutation(val[sensor].to_numpy())})
        increase[sensor] = rmse(cuts["rul"], model.predict(shuffled)[rows]) - base
    return pd.Series(increase, name="rmse_increase").sort_values(ascending=False)


def explain(best: str, train: pd.DataFrame) -> None:
    importance = sensor_permutation(best, train)
    importance.to_csv(RESULTS_DIR / "e11_permutation_importance.csv", index_label="sensor")
    fig, ax = plt.subplots(figsize=(7, 5))
    importance.head(12)[::-1].plot.barh(ax=ax)
    ax.set(xlabel="RMSE increase when shuffled", title=f"Sensor importance ({best})")
    savefig(fig, "sensor_importance.png")

    import shap

    model = joblib.load(MODELS_DIR / "xgboost_fd001.joblib")
    sample = train.iloc[np.random.default_rng(SEED).choice(len(train), 2000, replace=False)]
    # Compute features on whole trajectories, then take the sampled rows.
    matrix = model.matrix(train)[sample.index]
    values = shap.TreeExplainer(model.estimator_).shap_values(matrix)
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=model.columns_, name="mean_abs_shap")
    mean_abs.sort_values(ascending=False).to_csv(
        RESULTS_DIR / "e11_shap_xgboost.csv", index_label="feature"
    )
    shap.summary_plot(values, matrix, feature_names=model.columns_, max_display=12, show=False)
    savefig(plt.gcf(), "shap_xgboost.png")


def figures(
    table: pd.DataFrame,
    best: str,
    interval: ConformalInterval,
    test: pd.DataFrame,
    truth: pd.Series,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    table.set_index("model")[["cv_rmse", "test_rmse"]].plot.bar(ax=ax, rot=20)
    ax.set(ylabel="RMSE (cycles)", xlabel="", title="FD001 model comparison")
    savefig(fig, "model_comparison.png")

    result = pd.read_csv(FINAL_DIR / f"test_{best}.csv", index_col="unit_id")
    error = result["prediction"] - result["rul"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].scatter(result["rul"], result["prediction"], s=14)
    axes[0].plot([0, 160], [0, 160], "k--", lw=1)
    axes[0].set(xlabel="True RUL", ylabel="Predicted RUL", title="Actual vs predicted")
    axes[1].scatter(result["prediction"], error, s=14)
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set(xlabel="Predicted RUL", ylabel="Predicted - true", title="Residuals")
    axes[2].hist(error, bins=20)
    axes[2].set(xlabel="Predicted - true", title="Error distribution")
    savefig(fig, "final_errors.png")

    # Engine-level view: four test engines spread over the range of true final RUL.
    model = joblib.load(MODELS_DIR / f"{best}_fd001.joblib")
    order = truth.sort_values().index
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for ax, unit in zip(axes.flat, order[[5, 35, 65, 95]], strict=True):
        engine = test[test["unit_id"] == unit]
        predicted = model.predict(engine)
        lower, upper = interval.predict(predicted)
        ax.plot(
            engine["cycle"],
            truth[unit] + engine["cycle"].max() - engine["cycle"],
            "k--",
            label="true",
        )
        ax.plot(engine["cycle"], predicted, label="predicted")
        ax.fill_between(engine["cycle"], lower, upper, alpha=0.25, label="90% interval")
        ax.set(title=f"Test engine {unit}", xlabel="cycle", ylabel="RUL")
    axes[0, 0].legend()
    savefig(fig, "engine_predictions.png")


def report() -> None:
    train, test, truth = load_fd001()
    rows = [json.loads((FINAL_DIR / f"{n}.json").read_text()) for n in MODEL_NAMES]
    table = record("e14_final_evaluation", rows)
    best = table.loc[table["cv_rmse"].idxmin(), "model"]
    print("selected by CV:", best)

    interval_rows = []
    for name in MODEL_NAMES:
        cuts = near_cuts(name)
        result = pd.read_csv(FINAL_DIR / f"test_{name}.csv")
        for alpha in (0.1, 0.2):
            interval = ConformalInterval(alpha).fit(cuts["rul"], cuts["prediction"])
            lower, upper = interval.predict(result["prediction"])
            interval_rows.append(
                {
                    "run": f"{name} alpha={alpha}",
                    "model": name,
                    "nominal_coverage": 1 - alpha,
                    "test_picp": picp(result["rul"], lower, upper),
                    "test_mpiw": mpiw(lower, upper),
                    "q_low_rul": float(interval.q_[0]),
                    "q_mid_rul": float(interval.q_[1]),
                    "q_high_rul": float(interval.q_[2]),
                }
            )
    record("e12_uncertainty", interval_rows)

    cuts = near_cuts(best)
    interval = ConformalInterval(0.1).fit(cuts["rul"], cuts["prediction"])
    model = joblib.load(MODELS_DIR / f"{best}_fd001.joblib")
    row = table.set_index("model").loc[best]
    bundle = {
        "model": model,
        "interval": interval,
        "sensor_range": train[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        "metadata": {
            "model": best,
            "trained_on": "C-MAPSS FD001 (simulated data; not for real maintenance decisions)",
            "config": json.loads(row["config"]),
            "interval_nominal_coverage": 0.9,
            "cv_rmse": round(float(row["cv_rmse"]), 2),
            "test_rmse": round(float(row["test_rmse"]), 2),
            "version": "0.1.0",
        },
    }
    joblib.dump(bundle, MODELS_DIR / "aeroguard_fd001.joblib", compress=3)
    figures(table, best, interval, test, truth)
    explain(best, train)
    print(table.drop(columns=["run", "config"]).round(2).to_string(index=False))
    print(pd.DataFrame(interval_rows).drop(columns="run").round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "model":
        run_model(sys.argv[2])
    else:
        report()
