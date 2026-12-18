from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from streamlit.testing.v1 import AppTest

from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.conformal import ConformalInterval
from aeroguard.models import RULModel

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def write_bundles(directory: Path, fleet: pd.DataFrame) -> None:
    for regime in ("single_condition", "multi_condition"):
        bundle = {
            "model": RULModel(LinearRegression()).fit(fleet),
            "interval": ConformalInterval().fit(np.arange(50.0), np.arange(50.0) + 3),
            "metadata": {"regime": regime},
            "sensor_range": fleet[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        }
        joblib.dump(bundle, directory / f"aeroguard_{regime}.joblib")


def test_dashboard_renders_sample(fleet: pd.DataFrame, tmp_path: Path, monkeypatch) -> None:
    write_bundles(tmp_path, fleet)
    monkeypatch.setenv("AEROGUARD_MODELS_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert app.metric[0].value == "8"  # sample_mixed.csv holds eight engines
    assert {"single_condition", "multi_condition"} <= set(app.dataframe[0].value["regime"])


def test_dashboard_without_models(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AEROGUARD_MODELS_DIR", str(tmp_path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert "No trained model found" in app.error[0].value


@pytest.fixture(autouse=True)
def clear_streamlit_cache():
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
