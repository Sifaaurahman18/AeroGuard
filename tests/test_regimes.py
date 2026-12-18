import pandas as pd

from aeroguard.regimes import detect_regime


def test_detect_regime_per_engine(fleet: pd.DataFrame) -> None:
    frame = fleet[fleet["unit_id"] <= 2].copy()
    frame[["setting_1", "setting_2", "setting_3"]] = [0.001, 0.0002, 100.0]
    frame.loc[frame.index[-1], "setting_1"] = 35.0  # one off-sea-level cycle on engine 2
    assert detect_regime(frame).to_dict() == {1: "single_condition", 2: "multi_condition"}
