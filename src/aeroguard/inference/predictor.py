"""Prediction engine. A bundle carries the model, its preprocessing, interval and metadata."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aeroguard.data.loader import COLUMNS, SENSOR_COLUMNS

# Predictions at or above this are in the top interval bin, where a model trained on clipped
# targets cannot express long remaining lives (bin edge of the conformal interval).
EARLY_LIFE = 100.0


class InvalidInputError(ValueError):
    """Raised when observations cannot be used for prediction."""


def validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the observations sorted by engine and cycle, or raise ``InvalidInputError``."""
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise InvalidInputError(f"missing columns: {missing}")
    if frame.empty:
        raise InvalidInputError("no observations")
    frame = frame[list(COLUMNS)]
    if not all(pd.api.types.is_numeric_dtype(t) for t in frame.dtypes):
        raise InvalidInputError("all columns must be numeric")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise InvalidInputError("observations contain missing or infinite values")
    frame = frame.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    if (frame["cycle"] < 1).any():
        raise InvalidInputError("cycle must be at least 1")
    steps = frame.groupby("unit_id")["cycle"].diff().dropna()
    if (steps != 1).any():
        raise InvalidInputError("cycles must be consecutive, without duplicates, per engine")
    return frame


class Predictor:
    def __init__(self, bundle: dict) -> None:
        self.model = bundle["model"]
        self.interval = bundle["interval"]
        self.metadata = bundle["metadata"]
        self.sensor_range = bundle["sensor_range"]  # DataFrame with rows "min" and "max"

    @classmethod
    def load(cls, path: Path | str) -> "Predictor":
        """Load a portable model directory (model.json + weights.npz) or a legacy joblib file.

        Portable directories are safe to load. Joblib files are pickles: only load your own.
        """
        path = Path(path)
        if path.is_dir() and (path / "model.json").is_file():
            from aeroguard.inference.portable import load_bundle

            return cls(load_bundle(path))
        if path.is_file():
            return cls(joblib.load(path))
        raise FileNotFoundError(f"Model bundle not found: {path}")

    def _range_warnings(self, rows: pd.DataFrame) -> str:
        low, high = self.sensor_range.loc["min"], self.sensor_range.loc["max"]
        margin = 0.1 * (high - low)
        values = rows[list(SENSOR_COLUMNS)]
        outside = ((values < low - margin) | (values > high + margin)).any()
        names = list(outside[outside].index)
        return f"outside training range: {', '.join(names)}" if names else ""

    def predict(self, observations: pd.DataFrame) -> pd.DataFrame:
        """One row per engine: RUL at its last observed cycle with a prediction interval."""
        frame = validate_input(observations)
        prediction = self.model.predict_last(frame)
        lower, upper = self.interval.predict(prediction.to_numpy())
        engines = frame.groupby("unit_id")
        return pd.DataFrame(
            {
                "unit_id": prediction.index,
                "cycle": engines["cycle"].max().loc[prediction.index].to_numpy(),
                "predicted_rul": prediction.to_numpy(),
                "lower": lower,
                "upper": upper,
                "early_life": prediction.to_numpy() >= EARLY_LIFE,
                "warning": [self._range_warnings(engines.get_group(u)) for u in prediction.index],
            }
        )
