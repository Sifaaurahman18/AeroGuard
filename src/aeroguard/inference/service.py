"""Routes each engine to the model of its operating regime and parses user files."""

import io
from pathlib import Path

import pandas as pd

from aeroguard.data.loader import COLUMNS
from aeroguard.inference.predictor import InvalidInputError, Predictor, validate_input
from aeroguard.regimes import REGIMES, detect_regime

DISCLAIMER = (
    "Trained on simulated NASA C-MAPSS data. Research and education only; "
    "not for real maintenance decisions."
)
MAX_ROWS = 200_000  # protects a shared server from oversized uploads


def read_observations(content: bytes, filename: str = "") -> pd.DataFrame:
    """Parse a C-MAPSS text file (26 columns, no header) or a CSV with named columns."""
    text = content.decode("utf-8", errors="strict")
    if not text.strip():
        raise InvalidInputError("the file is empty")
    try:
        first_line = text.lstrip().splitlines()[0]
        if "unit_id" in first_line:
            frame = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        else:
            frame = pd.read_csv(io.StringIO(text), sep=r"\s+|,", header=None, engine="python")
            frame = frame.dropna(axis=1, how="all")
            if frame.shape[1] != len(COLUMNS):
                raise InvalidInputError(
                    f"{filename or 'file'}: expected {len(COLUMNS)} columns, found {frame.shape[1]}"
                )
            frame.columns = list(COLUMNS)
    except (pd.errors.ParserError, ValueError) as error:
        if isinstance(error, InvalidInputError):
            raise
        raise InvalidInputError(f"could not parse {filename or 'file'}: {error}") from error
    if len(frame) > MAX_ROWS:
        raise InvalidInputError(f"too many rows ({len(frame)}); the limit is {MAX_ROWS}")
    return frame


class AeroGuardService:
    """One predictor per regime; ``predict`` sends every engine to the matching model."""

    def __init__(self, predictors: dict[str, Predictor]) -> None:
        if not predictors:
            raise ValueError("at least one model bundle is required")
        self.predictors = predictors

    @classmethod
    def from_directory(cls, directory: Path | str) -> "AeroGuardService":
        """Load ``<regime>/model.json`` directories or legacy ``aeroguard_<regime>.joblib``."""
        directory = Path(directory)
        predictors = {}
        for regime in REGIMES:
            for candidate in (directory / regime, directory / f"aeroguard_{regime}.joblib"):
                if (candidate / "model.json").is_file() or candidate.is_file():
                    predictors[regime] = Predictor.load(candidate)
                    break
        if not predictors:
            raise FileNotFoundError(f"no model bundles found in {directory}")
        return cls(predictors)

    def metadata(self) -> dict[str, dict]:
        return {regime: predictor.metadata for regime, predictor in self.predictors.items()}

    def predict(self, observations: pd.DataFrame, regime: str = "auto") -> pd.DataFrame:
        frame = validate_input(observations)
        if regime == "auto":
            regimes = detect_regime(frame)
        elif regime in self.predictors:
            regimes = pd.Series(regime, index=frame["unit_id"].unique())
        else:
            raise InvalidInputError(
                f"unknown regime {regime!r}; use auto or {list(self.predictors)}"
            )
        results = []
        for name, units in regimes.groupby(regimes):
            if name not in self.predictors:
                raise InvalidInputError(f"no model available for {name} engines")
            part = frame[frame["unit_id"].isin(units.index)]
            results.append(self.predictors[name].predict(part).assign(regime=name))
        return pd.concat(results, ignore_index=True).sort_values("unit_id", ignore_index=True)

    def trajectory(self, observations: pd.DataFrame, unit_id: int, regime: str = "auto"):
        """Prediction and interval at every cycle of one engine (features are causal)."""
        frame = validate_input(observations)
        engine = frame[frame["unit_id"] == unit_id]
        if engine.empty:
            raise InvalidInputError(f"engine {unit_id} not found")
        name = detect_regime(engine).iloc[0] if regime == "auto" else regime
        predictor = self.predictors[name]
        predicted = predictor.model.predict(engine)
        lower, upper = predictor.interval.predict(predicted)
        return pd.DataFrame(
            {
                "cycle": engine["cycle"].to_numpy(),
                "predicted_rul": predicted,
                "lower": lower,
                "upper": upper,
            }
        )
