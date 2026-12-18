from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from aeroguard.data.loader import COLUMNS, SENSOR_COLUMNS
from aeroguard.evaluation.conformal import ConformalInterval
from aeroguard.inference import AeroGuardService, InvalidInputError, read_observations
from aeroguard.models import RULModel


@pytest.fixture
def models_dir(fleet: pd.DataFrame, tmp_path: Path) -> Path:
    for regime in ("single_condition", "multi_condition"):
        bundle = {
            "model": RULModel(LinearRegression()).fit(fleet),
            "interval": ConformalInterval().fit(np.arange(50.0), np.arange(50.0) + 3),
            "metadata": {"regime": regime},
            "sensor_range": fleet[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        }
        joblib.dump(bundle, tmp_path / f"aeroguard_{regime}.joblib")
    return tmp_path


@pytest.fixture
def sea_level(fleet: pd.DataFrame) -> pd.DataFrame:
    frame = fleet[fleet["unit_id"] <= 3].copy()
    frame[["setting_1", "setting_2", "setting_3"]] = [0.0, 0.0, 100.0]
    frame.loc[frame["unit_id"] == 3, "setting_1"] = 35.0
    return frame


@pytest.fixture
def client(models_dir: Path, monkeypatch) -> TestClient:
    from api import main

    monkeypatch.setenv("AEROGUARD_MODELS_DIR", str(models_dir))
    main.get_service.cache_clear()
    return TestClient(main.app)


def test_service_routes_engines_by_regime(models_dir: Path, sea_level: pd.DataFrame) -> None:
    out = AeroGuardService.from_directory(models_dir).predict(sea_level)
    assert out.set_index("unit_id")["regime"].to_dict() == {
        1: "single_condition",
        2: "single_condition",
        3: "multi_condition",
    }
    trajectory = AeroGuardService.from_directory(models_dir).trajectory(sea_level, 1)
    assert len(trajectory) == (sea_level["unit_id"] == 1).sum()


def test_read_observations_accepts_text_and_csv(sea_level: pd.DataFrame) -> None:
    text = sea_level.to_csv(sep=" ", header=False, index=False).encode()
    csv = sea_level.to_csv(index=False).encode()
    for content in (text, csv):
        frame = read_observations(content)
        assert list(frame.columns) == list(COLUMNS) and len(frame) == len(sea_level)
    with pytest.raises(InvalidInputError, match="expected 26 columns"):
        read_observations(b"1 2 3\n")
    with pytest.raises(InvalidInputError, match="empty"):
        read_observations(b"  \n")


def test_api_endpoints(client: TestClient, sea_level: pd.DataFrame) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert set(client.get("/models").json()["models"]) == {"single_condition", "multi_condition"}

    body = {"observations": sea_level.to_dict(orient="records")}
    response = client.post("/predict", json=body)
    assert response.status_code == 200
    assert [p["unit_id"] for p in response.json()["predictions"]] == [1, 2, 3]

    upload = {"file": ("engines.txt", sea_level.to_csv(sep=" ", header=False, index=False))}
    assert client.post("/predict/file", files=upload).status_code == 200


def test_api_rejects_invalid_input(client: TestClient, sea_level: pd.DataFrame) -> None:
    record = sea_level.iloc[0].to_dict()
    del record["sensor_4"]
    assert client.post("/predict", json={"observations": [record]}).status_code == 422
    assert client.post("/predict", json={"observations": []}).status_code == 422
    gap = sea_level[sea_level["cycle"] != 3].to_dict(orient="records")
    response = client.post("/predict", json={"observations": gap})
    assert response.status_code == 422 and "consecutive" in response.json()["detail"]
    bad_file = {"file": ("x.txt", "1 2 3\n")}
    assert client.post("/predict/file", files=bad_file).status_code == 422
