# Technical Decisions

## D001: conda-forge environment instead of venv + pip (Phase 0)

**Context.** The development machine is an Intel (x86_64) MacBook Air with a Core i3-1000NG4
(2 cores / 4 threads) and 8 GB RAM, with no GPU and no Homebrew.

**Decision.** Use a dedicated conda environment named `aeroguard`, with packages from
conda-forge only (`--override-channels`).

**Reasons.**
- XGBoost on macOS requires the OpenMP runtime (`libomp`). conda-forge provides it as a
  dependency (`llvm-openmp`). With pip, it must be installed separately, usually through
  Homebrew, which is not installed here.
- PyTorch no longer publishes new pip wheels for Intel macOS. A conda-forge dry run resolved
  CPU builds of PyTorch, XGBoost, SHAP, MAPIE and MLflow together for `osx-64` without
  conflicts. Runtime imports are verified in the phase that first needs each package.

**Consequences.**
- Dependencies are recorded in `environment.yml` and added phase by phase, not all at once.
- The project itself is installed in editable mode with `pip install -e . --no-deps`, so pip
  never pulls in dependencies outside conda.
- Compute is limited, so hyperparameter searches must stay small and any LSTM must stay compact.

## D002: Validation that mimics truncated test trajectories (Phase 4)

Row-level metrics over whole trajectories do not match how the test set is scored. Validation
engines are therefore scored at random truncation points against uncapped RUL, so that different
clipping thresholds are comparable. A 150-cycle horizon limits the influence of very early life.
See [experiments.md](experiments.md) for the caveat about this choice.

## D003: Own conformal implementation instead of MAPIE (Phase 9)

Calibration residuals must come from engine-grouped folds at truncation points. A short split
conformal quantile does this directly and is unit tested, without an extra dependency.

## D004: Final model selected by CV only (Phase 11)

The LSTM had the lowest CV RMSE. Official test labels were not used to choose any model,
threshold or feature set.

## D005: Seed ensemble for deployment (Phase 12)

A single LSTM varied from 15.3 to 20.0 CV RMSE across seeds (E10b). Deployed models average five
seeds. This costs five times the training time, but prediction stays fast.

## D006: One pooled model per operating regime (Phase 12)

Users rarely know an engine's fault mode, but the operating regime can be read from its settings.
Each engine is routed to a single-condition or multi-condition model trained on both subsets of
that regime. Pooled models beat the specialists on every subset in CV (E16).

## D007: Runtime dependencies separate from research dependencies (Phase 12)

`requirements.txt` (pip) holds only what prediction, the API and the dashboard need, pinned to the
versions tested here. PyTorch is taken from the CPU wheel index to avoid CUDA downloads. Intel
macOS uses `environment.yml`, because PyTorch 2.15 has no pip wheels for it.

## D008: Model bundles are pickles (Phase 12, superseded by D009)

Bundles were first distributed as joblib pickles: exact, but unsafe to load from untrusted
sources and tied to the library versions that wrote them.

## D009: Pickle-free model format for distribution (Phase 13)

Deployed models are stored as `model.json` (structure, metadata) plus `weights.npz` (arrays only,
loaded with `allow_pickle=False`), in `src/aeroguard/assets/models/`. KMeans and StandardScaler
are stored as their fitted statistics, so loading does not depend on the scikit-learn version.
Predictions from the portable files were identical (difference 0.0) to the original pickles on
all 104,897 rows of the four official test sets. Joblib files remain an internal training output.

## D010: Installable package with loose dependency bounds (Phase 13)

The distribution `aeroguard-ml` ships the models and samples and declares minimum versions only
(numpy 1.26, pandas 2.2, scikit-learn 1.6, torch 2.4), so it installs on Google Colab without
replacing preinstalled libraries. The minimums were tested with the installed wheel in a second
environment. scikit-learn 1.6 is required by the engine-grouped shuffled folds used in training.
`requirements.txt` keeps the exact development versions.
