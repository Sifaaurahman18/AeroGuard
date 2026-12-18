"""Operating regimes and pooled training data for the deployable models.

Every C-MAPSS engine runs either entirely at sea level (FD001, FD003) or across six operating
conditions (FD002, FD004); this separates all 1,416 engines in the dataset without error.
"""

import pandas as pd

from aeroguard.config import DATA_DIR
from aeroguard.data import load_trajectories

REGIMES: dict[str, tuple[str, ...]] = {
    "single_condition": ("FD001", "FD003"),
    "multi_condition": ("FD002", "FD004"),
}
N_REGIME_CONDITIONS = {"single_condition": 1, "multi_condition": 6}
UNIT_OFFSET = 1000  # pooled unit_id = subset position * UNIT_OFFSET + original unit_id


def off_sea_level(frame: pd.DataFrame) -> pd.Series:
    """True for rows not at the sea-level condition (settings near 0, 0, 100)."""
    return (
        (frame["setting_1"].abs() > 1)
        | (frame["setting_2"].abs() > 0.1)
        | ((frame["setting_3"] - 100).abs() > 1e-6)
    )


def detect_regime(frame: pd.DataFrame) -> pd.Series:
    """Regime per engine, indexed by ``unit_id``."""
    multi = off_sea_level(frame).groupby(frame["unit_id"]).any()
    return multi.map({True: "multi_condition", False: "single_condition"}).rename("regime")


def pooled_training_data(regime: str) -> pd.DataFrame:
    """Training engines of every subset in ``regime``, with unique unit IDs and a subset column."""
    frames = []
    for position, subset in enumerate(REGIMES[regime], start=1):
        frame = load_trajectories(DATA_DIR / f"train_{subset}.txt")
        frame["unit_id"] += position * UNIT_OFFSET
        frames.append(frame.assign(subset=subset))
    return pd.concat(frames, ignore_index=True)
