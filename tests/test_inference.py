from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.conformal import ConformalInterval
from aeroguard.inference import InvalidInputError, Predictor, validate_input
from aeroguard.models import RULModel


@pytest.fixture
def bundle_path(fleet: pd.DataFrame, tmp_path: Path) -> Path:
    model = RULModel(LinearRegression()).fit(fleet)
    bundle = {
        "model": model,
        "interval": ConformalInterval().fit(np.arange(50.0), np.arange(50.0) + 3),
        "metadata": {"model": "linear"},
        "sensor_range": fleet[list(SENSOR_COLUMNS)].agg(["min", "max"]),
    }
    joblib.dump(bundle, tmp_path / "bundle.joblib")
    return tmp_path / "bundle.joblib"


def test_load_and_predict(bundle_path: Path, fleet: pd.DataFrame) -> None:
    out = Predictor.load(bundle_path).predict(fleet[fleet["unit_id"] <= 3])
    assert list(out["unit_id"]) == [1, 2, 3]
    assert (out["lower"] <= out["predicted_rul"]).all()
    assert (out["predicted_rul"] <= out["upper"]).all()
    assert (out["warning"] == "").all()


def test_out_of_range_sensor_is_flagged(bundle_path: Path, fleet: pd.DataFrame) -> None:
    broken = fleet[fleet["unit_id"] == 1].assign(sensor_2=99.0)
    assert "sensor_2" in Predictor.load(bundle_path).predict(broken)["warning"][0]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="sensor_4"), "missing columns"),
        (lambda f: f.iloc[0:0], "no observations"),
        (lambda f: f.assign(sensor_3=np.nan), "missing or infinite"),
        (lambda f: f.assign(sensor_3="x"), "numeric"),
        (lambda f: f.drop(index=f.index[3]), "consecutive"),
    ],
)
def test_invalid_input_is_rejected(fleet: pd.DataFrame, change, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        validate_input(change(fleet[fleet["unit_id"] == 1]))


def test_missing_bundle(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Predictor.load(tmp_path / "none.joblib")
