"""Remaining Useful Life targets for run-to-failure trajectories."""

import pandas as pd


def add_rul(frame: pd.DataFrame, cap: int | None = None) -> pd.Series:
    """RUL = failure cycle - current cycle, optionally clipped at ``cap``.

    Only valid for complete (training) trajectories, where the last row is the failure.
    """
    rul = frame.groupby("unit_id")["cycle"].transform("max") - frame["cycle"]
    if cap is not None:
        rul = rul.clip(upper=cap)
    return rul.rename("rul")
