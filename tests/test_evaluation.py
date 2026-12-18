import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from aeroguard.evaluation.conformal import ConformalInterval, conformal_quantile
from aeroguard.evaluation.metrics import mae, mpiw, nasa_score, picp, rmse
from aeroguard.evaluation.validation import cross_validate, engine_folds, sample_cuts
from aeroguard.models import RULModel


def test_metrics_and_score_sign_convention() -> None:
    assert mae([0, 0], [3, -4]) == 3.5
    assert rmse([0, 0], [3, -4]) == math.sqrt(12.5)
    assert nasa_score([50], [60]) == math.expm1(1.0)  # late
    assert nasa_score([50], [37]) == math.expm1(1.0)  # early by 13
    assert nasa_score([50], [60]) > nasa_score([50], [40])
    assert picp([1, 5], [0, 0], [2, 2]) == 0.5
    assert mpiw([0, 0], [2, 4]) == 3.0


def test_folds_never_share_engines(fleet: pd.DataFrame) -> None:
    seen: list[int] = []
    for train, val in engine_folds(fleet):
        assert not set(train["unit_id"]) & set(val["unit_id"])
        seen.extend(val["unit_id"].unique())
    assert sorted(seen) == list(range(1, 13))


def test_cuts_are_reproducible_and_before_failure(fleet: pd.DataFrame) -> None:
    cuts = sample_cuts(fleet)
    pd.testing.assert_frame_equal(cuts, sample_cuts(fleet))
    life = fleet.groupby("unit_id")["cycle"].max()
    assert (cuts["cycle"] < cuts["unit_id"].map(life)).all()


def test_model_fit_predict(fleet: pd.DataFrame) -> None:
    model = RULModel(LinearRegression(), "rolling", window=10).fit(fleet)
    assert "sensor_1" not in model.columns_
    assert (model.predict(fleet) >= 0).all()
    assert list(model.predict_last(fleet).index) == list(range(1, 13))


def test_cross_validate_scores_every_cut(fleet: pd.DataFrame) -> None:
    result = cross_validate(lambda: RULModel(LinearRegression()), fleet, n_jobs=1)
    assert len(result.cuts) == len(sample_cuts(fleet))
    assert result.metrics["rmse"] > 0
    assert result.metrics["rmse_all_cuts"] > 0


def test_conformal_quantile_and_interval() -> None:
    assert conformal_quantile(np.arange(1, 11), alpha=0.2) == 9
    interval = ConformalInterval(alpha=0.1).fit(np.arange(200.0), np.arange(200.0) + 2)
    lower, upper = interval.predict([1.0, 150.0])
    assert lower[0] == 0 and upper[1] == 152


def test_asymmetric_interval_widens_only_the_long_side() -> None:
    from aeroguard.evaluation.conformal import AsymmetricConformalInterval

    pred = np.full(400, 120.0)
    truth = pred + np.r_[np.zeros(200), np.linspace(0, 100, 200)]  # truth never below pred
    interval = AsymmetricConformalInterval(alpha=0.1).fit(truth, pred)
    lower, upper = interval.predict([120.0])
    assert lower[0] == 120.0 and upper[0] > 180.0
