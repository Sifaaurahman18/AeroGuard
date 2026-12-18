"""Project-wide constants. Every experiment reads these, so runs are reproducible."""

from pathlib import Path

# Files shipped inside the package (available after ``pip install``).
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEPLOYED_MODELS_DIR = ASSETS_DIR / "models"
SAMPLES_DIR = ASSETS_DIR / "samples"

# Research paths: only meaningful in a clone of the repository.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw" / "CMAPSSData"
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
MODELS_DIR = ROOT / "models"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"

SEED = 42
RUL_CAP = 125  # default clipping threshold; compared against others in E07
WINDOW = 30  # cycles used by rolling features and sequence models
N_FOLDS = 5  # engine-level cross-validation folds
N_CUTS = 10  # truncation points sampled per validation engine
EVAL_HORIZON = 150  # selection metrics use cuts with true RUL <= this (planning horizon)
MIN_CUT = 30  # shortest history at which a validation engine is truncated
# Operating conditions per subset, as documented in the dataset readme.
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
