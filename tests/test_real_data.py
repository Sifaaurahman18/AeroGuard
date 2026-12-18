"""Integrity checks on the downloaded dataset. Skipped when the data is not present."""

from pathlib import Path

import pytest

from aeroguard.data import SUBSETS, load_rul, load_trajectories

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "CMAPSSData"

pytestmark = pytest.mark.skipif(not DATA_DIR.is_dir(), reason="C-MAPSS data not downloaded")

# (train rows, train engines, test rows, test engines)
EXPECTED = {
    "FD001": (20631, 100, 13096, 100),
    "FD002": (53759, 260, 33991, 259),
    "FD003": (24720, 100, 16596, 100),
    "FD004": (61249, 249, 41214, 248),
}


@pytest.mark.parametrize("subset", SUBSETS)
def test_subset_shape_and_alignment(subset: str) -> None:
    train = load_trajectories(DATA_DIR / f"train_{subset}.txt")
    test = load_trajectories(DATA_DIR / f"test_{subset}.txt")
    rul = load_rul(DATA_DIR / f"RUL_{subset}.txt")

    observed = (len(train), train["unit_id"].nunique(), len(test), test["unit_id"].nunique())
    assert observed == EXPECTED[subset]
    assert list(rul.index) == sorted(test["unit_id"].unique())
