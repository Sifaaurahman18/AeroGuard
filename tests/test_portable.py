import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aeroguard.data.loader import SENSOR_COLUMNS
from aeroguard.evaluation.conformal import AsymmetricConformalInterval
from aeroguard.inference.portable import export_bundle, load_bundle
from aeroguard.models import EnsembleRULModel
from aeroguard.models.sequence import LSTMRULModel


def two_conditions(fleet: pd.DataFrame) -> pd.DataFrame:
    frame = fleet.copy()
    odd = frame["cycle"] % 2 == 1
    frame.loc[odd, ["setting_1", "setting_2", "setting_3"]] = [35.0, 0.84, 100.0]
    frame.loc[~odd, ["setting_1", "setting_2", "setting_3"]] = [0.0, 0.0, 100.0]
    frame.loc[odd, "sensor_3"] += 5.0
    return frame


@pytest.mark.parametrize("n_conditions", [1, 2])
def test_roundtrip_gives_identical_predictions(
    fleet: pd.DataFrame, tmp_path: Path, n_conditions: int
) -> None:
    frame = two_conditions(fleet) if n_conditions == 2 else fleet
    members = [
        LSTMRULModel(n_conditions=n_conditions, window=10, hidden=4, max_epochs=1, seed=s)
        for s in (1, 2)
    ]
    model = EnsembleRULModel(members).fit(frame)
    interval = AsymmetricConformalInterval().fit(np.arange(100.0), np.arange(100.0) + 2)
    bundle = {
        "model": model,
        "interval": interval,
        "sensor_range": frame[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        "metadata": {"regime": "test"},
    }
    export_bundle(bundle, tmp_path / "bundle")
    restored = load_bundle(tmp_path / "bundle")

    np.testing.assert_array_equal(restored["model"].predict(frame), model.predict(frame))
    for got, expected in zip(
        restored["interval"].predict([10.0, 70.0, 120.0]),
        interval.predict([10.0, 70.0, 120.0]),
        strict=True,
    ):
        np.testing.assert_array_equal(got, expected)
    assert restored["metadata"] == {"regime": "test"}
    # Plain arrays only: the weights file must load without pickle support.
    with np.load(tmp_path / "bundle" / "weights.npz", allow_pickle=False) as data:
        assert all(data[name].dtype != object for name in data.files)


def test_unknown_format_version_is_rejected(fleet: pd.DataFrame, tmp_path: Path) -> None:
    model = LSTMRULModel(window=10, hidden=4, max_epochs=1).fit(fleet)
    bundle = {
        "model": model,
        "interval": AsymmetricConformalInterval().fit(np.arange(50.0), np.arange(50.0)),
        "sensor_range": fleet[list(SENSOR_COLUMNS)].agg(["min", "max"]),
        "metadata": {},
    }
    export_bundle(bundle, tmp_path)
    spec = json.loads((tmp_path / "model.json").read_text())
    spec["format_version"] = 99
    (tmp_path / "model.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="unsupported model format"):
        load_bundle(tmp_path)
