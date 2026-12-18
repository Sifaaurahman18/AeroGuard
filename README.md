<p align="center">
  <img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/hero.svg" alt="AeroGuard: the predicted remaining useful life of a simulated turbofan test engine draws itself with its 90% interval" width="100%">
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-open%20notebook-38d6ee?style=flat-square&labelColor=071426&logo=googlecolab&logoColor=38d6ee" alt="Open in Colab"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.10-38d6ee?style=flat-square&labelColor=071426" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-CPU%20only-38d6ee?style=flat-square&labelColor=071426" alt="PyTorch, CPU only">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-38d6ee?style=flat-square&labelColor=071426" alt="MIT license"></a>
</p>

<p align="center">
  <b>How many cycles does this engine have left?</b><br>
  Give AeroGuard an engine's sensor history and get its Remaining Useful Life with a 90% prediction interval.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="#dashboard-and-api">Dashboard and API</a> ·
  <a href="docs/experiments.md">Experiment log</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

**AeroGuard** is a predictive-maintenance project on multivariate time series: a Python package
with trained models, a Colab notebook, a web dashboard, a REST API, and the research pipeline
that produced them.

> **Simulated data, research and education only.** The models are trained on NASA C-MAPSS, which
> is produced by an engine simulator. It is not flight telemetry. Nothing here is certified or
> suitable for real maintenance decisions.

## Installation

```bash
pip install "aeroguard @ git+https://github.com/Sifaaurahman18/AeroGuard.git"
```

The trained models and sample data are inside the package, so no training or dataset download is
needed. Optional extras: `[app]` dashboard, `[api]` REST API, `[plot]` Matplotlib, `[test]` tests.

No local setup: [open the notebook in Colab](https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb)
and choose **Runtime > Run all**.

## Quick start

```python
import aeroguard

service = aeroguard.load()  # models shipped with the package
engines = aeroguard.load_sample("mixed")  # or aeroguard.read_file("my_engines.csv")
service.predict(engines)
```

```text
 unit_id  cycle  predicted_rul  lower  upper  early_life            regime
       1     31          124.2   97.2  270.2        True  single_condition
       2    184           15.8    7.1   23.9       False  single_condition
       3    203            7.3    0.0   15.4       False  single_condition
     ...
       8    266           15.5    5.8   24.5       False   multi_condition
```

| Field | Meaning |
|---|---|
| `predicted_rul` | Predicted remaining operating cycles |
| `lower`, `upper` | 90% prediction interval |
| `early_life` | Prediction of 100 or more: little wear visible yet, the real RUL can be much longer |
| `regime` | Which model was used, chosen automatically per engine |
| `warning` | Sensors outside the range seen in training |

**Input:** one row per engine per cycle with 26 numbers (`unit_id, cycle, setting_1..3,
sensor_1..21`), as a C-MAPSS text file or a CSV with those column names. Cycles must be
consecutive. Examples: [src/aeroguard/assets/samples/](src/aeroguard/assets/samples/).

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/pipeline.svg" alt="Sensor history is validated, routed to a single-condition or multi-condition LSTM ensemble, and returned with a conformal interval" width="100%">
</p>

- **Routing:** an engine that ever leaves the sea-level operating condition goes to the
  multi-condition model. The rule separates all 1,416 engines of C-MAPSS correctly.
- **Models:** per regime, five LSTMs trained with different seeds and averaged, because a single
  LSTM varied from 15.3 to 20.0 RMSE between seeds in cross-validation.
- **No leakage:** engine-grouped validation, preprocessing fitted on training engines only, and
  features that use only current and past cycles (unit tested).
- **Uncertainty:** conformal intervals from out-of-fold errors, wider early in an engine's life
  and narrow close to failure.

## Results

<p align="center">
  <img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/results.svg" alt="Test RMSE on FD001: LSTM ensemble 13.12, single LSTM 14.25, SVR 16.47, XGBoost 16.57, random forest 16.88, linear regression 18.86" width="100%">
</p>

A mean-value baseline scores 43.07. Deployed models on all four official NASA test sets:

| Test set | Conditions | Fault modes | RMSE | MAE | RMSE, true RUL <= 150 | Interval coverage |
|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | 13.12 | 9.72 | 13.12 | 0.96 |
| FD003 | 1 | 2 | 13.09 | 9.02 | 13.09 | 0.94 |
| FD002 | 6 | 1 | 24.71 | 15.68 | 13.62 | 0.93 |
| FD004 | 6 | 2 | 24.32 | 16.13 | 13.46 | 0.94 |

The FD002/FD004 gap comes from engines with more than 150 remaining cycles, which the model
underestimates by design. The interval method was revised after seeing test results, so the
coverage column is not unbiased; on held-out training engines it was 0.89 and 0.91 for a nominal
0.90. Details: [experiment E17](docs/experiments.md#e17-deployable-models).

<details>
<summary><b>More plots</b>: errors, engine trajectories, sensor importance, SHAP</summary>

![Errors of the FD001 model](docs/figures/final_errors.png)
![Predictions over engine life](docs/figures/engine_predictions.png)
![Sensor importance](docs/figures/sensor_importance.png)
![SHAP values for XGBoost](docs/figures/shap_xgboost.png)

</details>

## Dashboard and API

```bash
git clone https://github.com/Sifaaurahman18/AeroGuard.git && cd AeroGuard
pip install -r requirements.txt

streamlit run app/streamlit_app.py          # dashboard
uvicorn api.main:app --port 8000            # API, docs at http://127.0.0.1:8000/docs
python scripts/predict.py src/aeroguard/assets/samples/sample_mixed.csv
```

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /models` | Status and model metadata |
| `POST /predict` | JSON observations |
| `POST /predict/file` | Upload a `.txt` or `.csv` file |

Intel macOS has no recent PyTorch pip wheels: use `conda env create -f environment.yml`, then
`pip install -e . --no-deps`. Hosting: [deployment guide](docs/deployment.md).

## Reproduce the research

<details>
<summary>Full pipeline (CPU only, several hours on a dual-core laptop)</summary>

```bash
conda env create -f environment.yml && conda activate aeroguard && pip install -e . --no-deps
python -m aeroguard.data.download                  # NASA C-MAPSS, 12 MB, verified by MD5
pytest
python scripts/build_eda_notebook.py               # E01
python scripts/run_classical.py baseline           # E04, E05
for m in linear random_forest xgboost svr; do python scripts/run_classical.py search $m; done
python scripts/run_lstm.py                         # E10
for m in mean_baseline linear random_forest xgboost svr lstm; do
  python scripts/run_final.py model $m
done
python scripts/run_final.py report                 # E11, E12, E14
for s in 1 2 3 4; do python scripts/run_seeds.py $s; done           # E10b
for s in FD001 FD002 FD003 FD004; do python scripts/run_generalization.py transfer $s; done
python scripts/run_generalization.py ablation      # E13
python scripts/run_generalization.py robustness    # E15
for seed in 42 1; do                               # E16
  for s in pooled FD002 FD004; do python scripts/run_regimes.py multi_condition $s $seed; done
  for s in pooled FD003; do python scripts/run_regimes.py single_condition $s $seed; done
done
python scripts/build_bundles.py single_condition   # E17
python scripts/build_bundles.py multi_condition
python scripts/make_samples.py
python scripts/make_results_tables.py
python scripts/build_readme_assets.py
python scripts/build_colab_notebook.py --execute
```

Seeds are fixed; small numerical differences are possible across machines.

</details>

Documentation: [experiments E01 to E17](docs/experiments.md) ·
[result tables](docs/results.md) · [technical decisions](docs/decisions.md) ·
[dataset](docs/dataset.md)

## Limitations

- Simulated data only; real engines differ in sensors, noise, maintenance and failure modes.
- Remaining lives above about 125 cycles are underestimated; such predictions are flagged.
- Accuracy drops with short histories (FD001 test RMSE 28.2 with only 10 cycles).
- Hyperparameters were tuned on FD001 only, with small grids.
- No research novelty is claimed; no literature review has been carried out.

## License and data

Code and trained model files: [MIT License](LICENSE), Copyright (c) 2026 Sifa Aurahman. The
software comes without warranty.

Data: NASA Prognostics Center of Excellence, C-MAPSS, via
<https://zenodo.org/records/15346912> (CC-BY-4.0). Keep this citation when redistributing:
A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", PHM08, Denver, CO, 2008.
