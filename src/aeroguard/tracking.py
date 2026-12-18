"""Run records: one CSV per experiment. ``scripts/log_to_mlflow.py`` mirrors them to MLflow."""

import pandas as pd

from aeroguard.config import RESULTS_DIR


def record(experiment: str, rows: list[dict]) -> pd.DataFrame:
    """Write ``rows`` to ``experiments/results/<experiment>.csv``."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / f"{experiment}.csv", index=False, float_format="%.4f")
    return table
