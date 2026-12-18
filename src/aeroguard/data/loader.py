"""Parsers for the whitespace-separated C-MAPSS text files.

Each trajectory file has 26 columns and no header. Each RUL file has one value per line,
where line ``i`` belongs to the test engine with ``unit_id == i``.
"""

from pathlib import Path

import pandas as pd

SUBSETS: tuple[str, ...] = ("FD001", "FD002", "FD003", "FD004")
SETTING_COLUMNS: tuple[str, ...] = tuple(f"setting_{i}" for i in range(1, 4))
SENSOR_COLUMNS: tuple[str, ...] = tuple(f"sensor_{i}" for i in range(1, 22))
COLUMNS: tuple[str, ...] = ("unit_id", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS)


class DatasetValidationError(ValueError):
    """Raised when a dataset file does not match the expected structure."""


def _read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return pd.read_csv(path, sep=r"\s+", header=None)


def load_trajectories(path: Path | str) -> pd.DataFrame:
    """Load a train or test trajectory file and validate its structure.

    Checks: 26 columns, no missing values, integer identifiers, engine IDs numbered 1..N,
    and cycles that run 1, 2, 3, ... without gaps within each engine.
    """
    path = Path(path)
    frame = _read_table(path)
    if frame.shape[1] != len(COLUMNS):
        raise DatasetValidationError(
            f"{path.name}: expected {len(COLUMNS)} columns, found {frame.shape[1]}"
        )
    frame.columns = list(COLUMNS)
    if frame.isna().any().any():
        raise DatasetValidationError(f"{path.name}: contains missing values")

    for column in ("unit_id", "cycle"):
        if not pd.api.types.is_integer_dtype(frame[column]):
            raise DatasetValidationError(f"{path.name}: column '{column}' must be integer")

    unit_ids = frame["unit_id"].unique()
    if sorted(unit_ids) != list(range(1, len(unit_ids) + 1)):
        raise DatasetValidationError(f"{path.name}: engine IDs are not numbered 1..N")

    expected_cycle = frame.groupby("unit_id").cumcount() + 1
    if not (frame["cycle"] == expected_cycle).all():
        raise DatasetValidationError(f"{path.name}: cycles are not consecutive from 1")

    return frame


def load_rul(path: Path | str) -> pd.Series:
    """Load an official RUL file as a Series indexed by ``unit_id``."""
    path = Path(path)
    frame = _read_table(path)
    if frame.shape[1] != 1:
        raise DatasetValidationError(f"{path.name}: expected 1 column, found {frame.shape[1]}")
    values = frame[0]
    if not pd.api.types.is_integer_dtype(values) or (values < 0).any():
        raise DatasetValidationError(f"{path.name}: RUL values must be non-negative integers")
    index = pd.RangeIndex(1, len(values) + 1, name="unit_id")
    return pd.Series(values.to_numpy(), index=index, name="rul")
