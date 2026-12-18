import numpy as np
import pandas as pd
import pytest

from aeroguard.features import FEATURE_SETS, ConditionNormalizer, add_rul, build_features


def test_rul_counts_down_to_zero_and_caps(fleet: pd.DataFrame) -> None:
    rul = add_rul(fleet)
    assert (rul.groupby(fleet["unit_id"]).last() == 0).all()
    assert (rul.groupby(fleet["unit_id"]).first() == fleet.groupby("unit_id").size() - 1).all()
    assert add_rul(fleet, cap=20).max() == 20


@pytest.mark.parametrize("kind", FEATURE_SETS)
def test_features_do_not_use_the_future(fleet: pd.DataFrame, kind: str) -> None:
    full = build_features(fleet, kind, window=10)
    past = fleet[fleet["cycle"] <= 25]
    truncated = build_features(past, kind, window=10)
    pd.testing.assert_frame_equal(truncated, full.loc[past.index])


def test_features_do_not_cross_engines(fleet: pd.DataFrame) -> None:
    alone = build_features(fleet[fleet["unit_id"] == 2], "trend", window=10)
    together = build_features(fleet, "trend", window=10)
    pd.testing.assert_frame_equal(alone, together.loc[alone.index])


def test_normalizer_uses_only_fit_statistics(fleet: pd.DataFrame) -> None:
    normalizer = ConditionNormalizer().fit(fleet[fleet["unit_id"] <= 6])
    subset = fleet[fleet["unit_id"] == 9]
    np.testing.assert_allclose(
        normalizer.transform(subset)["sensor_2"],
        normalizer.transform(fleet).loc[subset.index, "sensor_2"],
    )
    assert (normalizer.transform(fleet)["sensor_1"] == 0).all()
