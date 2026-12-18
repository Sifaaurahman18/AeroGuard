"""Causal time-series features: each row uses only the current and earlier cycles."""

import pandas as pd

from aeroguard.data.loader import SENSOR_COLUMNS, SETTING_COLUMNS

FEATURE_SETS = ("raw", "rolling", "trend")


def build_features(frame: pd.DataFrame, kind: str = "raw", window: int = 30) -> pd.DataFrame:
    """Return a feature matrix aligned row-for-row with ``frame``.

    ``raw``: cycle, settings, sensors. ``rolling``: adds rolling mean and std.
    ``trend``: adds first difference and change across the window.
    """
    if kind not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set {kind!r}; choose from {FEATURE_SETS}")
    base = frame[["cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]].astype(float)
    if kind == "raw":
        return base

    sensors = list(SENSOR_COLUMNS)
    units = frame["unit_id"]
    grouped = base[sensors].groupby(units)
    rolling = grouped.rolling(window, min_periods=1)
    parts = [
        base,
        rolling.mean().droplevel(0).sort_index().add_suffix("_mean"),
        rolling.std().droplevel(0).sort_index().fillna(0.0).add_suffix("_std"),
    ]
    if kind == "trend":
        parts.append(grouped.diff().fillna(0.0).add_suffix("_diff"))
        start = grouped.shift(window - 1).fillna(grouped.transform("first"))
        parts.append((base[sensors] - start).add_suffix("_delta"))
    return pd.concat(parts, axis=1)
