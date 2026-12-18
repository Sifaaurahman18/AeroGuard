import numpy as np
import pandas as pd

from aeroguard.models.sequence import LSTMRULModel, window_index


def test_windows_stay_inside_one_engine() -> None:
    index = window_index(np.array([1, 1, 1, 2, 2]), window=3)
    assert index.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4]]


def test_lstm_prediction_is_causal(fleet: pd.DataFrame) -> None:
    model = LSTMRULModel(window=10, hidden=4, max_epochs=1).fit(fleet)
    past = fleet[fleet["cycle"] <= 30]
    np.testing.assert_allclose(model.predict(past), model.predict(fleet)[past.index], rtol=1e-5)
