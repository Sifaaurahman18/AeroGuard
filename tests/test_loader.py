from pathlib import Path

import pytest

from aeroguard.data import (
    COLUMNS,
    DatasetValidationError,
    load_rul,
    load_trajectories,
)


def make_row(unit: int, cycle: int, n_columns: int = 26) -> str:
    # The original files end each line with trailing spaces.
    return " ".join([str(unit), str(cycle), *["0.5"] * (n_columns - 2)]) + "  "


def write(tmp_path: Path, lines: list[str]) -> Path:
    path = tmp_path / "data.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_loads_valid_file(tmp_path: Path) -> None:
    frame = load_trajectories(write(tmp_path, [make_row(1, 1), make_row(1, 2), make_row(2, 1)]))
    assert tuple(frame.columns) == COLUMNS
    assert frame.shape == (3, 26)


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([make_row(1, 1, n_columns=25)], "expected 26 columns"),
        ([make_row(1, 1), make_row(1, 3)], "not consecutive"),
        ([make_row(2, 1)], "numbered 1..N"),
        ([make_row(1, 1), make_row(1, 2, n_columns=25)], "missing values"),
    ],
)
def test_rejects_invalid_file(tmp_path: Path, lines: list[str], message: str) -> None:
    with pytest.raises(DatasetValidationError, match=message):
        load_trajectories(write(tmp_path, lines))


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_trajectories(tmp_path / "absent.txt")


def test_rul_is_indexed_by_engine_id(tmp_path: Path) -> None:
    rul = load_rul(write(tmp_path, ["112 ", "98 "]))
    assert rul.to_dict() == {1: 112, 2: 98}


def test_rul_rejects_negative_values(tmp_path: Path) -> None:
    with pytest.raises(DatasetValidationError, match="non-negative"):
        load_rul(write(tmp_path, ["-1"]))
