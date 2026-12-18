import numpy as np
import pandas as pd
import pytest

from aeroguard.data import COLUMNS


@pytest.fixture
def fleet() -> pd.DataFrame:
    """Twelve synthetic engines with one degrading, one noisy and many constant sensors."""
    rng = np.random.default_rng(0)
    frames = []
    for unit in range(1, 13):
        life = int(rng.integers(60, 90))
        frame = pd.DataFrame(1.0, index=range(life), columns=list(COLUMNS))
        frame["unit_id"] = unit
        frame["cycle"] = np.arange(1, life + 1)
        frame["sensor_2"] = np.arange(life) / life + rng.normal(0, 0.01, life)
        frame["sensor_3"] = rng.normal(0, 1, life)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
