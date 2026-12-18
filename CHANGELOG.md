# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-18

### Added
- Installable package `aeroguard` with the trained models and sample data included.
- Simple API: `aeroguard.load()`, `aeroguard.load_sample()`, `aeroguard.read_file()`.
- Google Colab notebook `notebooks/AeroGuard_Colab.ipynb`.
- Pickle-free model format (`model.json` + `weights.npz`).
- Python dataset downloader `python -m aeroguard.data.download` with resume and checksum check.
- MIT license.
- Dashboard opens on the most urgent engine, with readable column names and a dark theme.
- Animated README graphics, generated from real model output by `scripts/build_readme_assets.py`.

### Changed
- The project is named AeroGuard; the distribution and import name are both `aeroguard`.
- Deployed models moved from `models/*.joblib` to `src/aeroguard/assets/models/`.
- Sample data moved from `app/samples/` to `src/aeroguard/assets/samples/`.
- Minimum supported versions: Python 3.10, numpy 1.26, pandas 2.2, scikit-learn 1.6, torch 2.4.

### Fixed
- Downloads no longer hang when the server sends data very slowly: each attempt now has a total
  time limit before resuming.

## [0.1.0] - 2026-12-17

### Added
- Research pipeline E01 to E17 on NASA C-MAPSS: five model families, RUL clipping, feature
  engineering, LSTM seed ensembles, conformal intervals, cross-subset and robustness tests.
- Automatic routing by operating regime with two pooled 5-seed LSTM ensembles.
- REST API (FastAPI), dashboard (Streamlit) and command-line prediction.
