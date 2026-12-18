"""AeroGuard ML: Remaining Useful Life prediction on the NASA C-MAPSS dataset.

Quick start::

    import aeroguard

    service = aeroguard.load()                  # models shipped with the package
    engines = aeroguard.load_sample("mixed")    # or your own DataFrame / file
    service.predict(engines)

Trained on simulated data: research and education only, not for real maintenance decisions.
"""

__version__ = "0.2.0"

SAMPLES = ("fd001", "fd004", "mixed")


def load(models_dir=None):
    """Return an :class:`~aeroguard.inference.AeroGuardService` with the packaged models."""
    from aeroguard.config import DEPLOYED_MODELS_DIR
    from aeroguard.inference import AeroGuardService

    return AeroGuardService.from_directory(models_dir or DEPLOYED_MODELS_DIR)


def load_sample(name: str = "mixed"):
    """Small sample of official C-MAPSS test engines (CC-BY-4.0, NASA PCoE) as a DataFrame."""
    import pandas as pd

    from aeroguard.config import SAMPLES_DIR

    if name not in SAMPLES:
        raise ValueError(f"unknown sample {name!r}; choose from {SAMPLES}")
    return pd.read_csv(SAMPLES_DIR / f"sample_{name}.csv")


def read_file(path):
    """Read a C-MAPSS text file or a CSV with named columns into a DataFrame."""
    from pathlib import Path

    from aeroguard.inference import read_observations

    path = Path(path)
    return read_observations(path.read_bytes(), path.name)
