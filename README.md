# AeroGuard ML

**Intelligent Engine Health & Remaining Useful Life Prediction System**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![CPU only](https://img.shields.io/badge/runs%20on-CPU-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

AeroGuard ML predicts the Remaining Useful Life (RUL) of turbofan engines, in operating cycles,
from their sensor history, together with a 90% prediction interval. It includes a reproducible
research pipeline, a REST API and a web dashboard.

> **Simulated data, research and education only.** The models are trained on NASA C-MAPSS,
> which is produced by an engine simulator. It is not flight telemetry. Nothing here is certified
> or suitable for real maintenance decisions.

## Use it

### Fastest: Google Colab

[Open the notebook in Colab](https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb)
and choose **Runtime > Run all**. It installs AeroGuard, predicts on sample engines, lets you
upload your own file, and reproduces the official test results. No GPU or API key is needed.

### 1. Install

```bash
pip install "aeroguard-ml @ git+https://github.com/Sifaaurahman18/AeroGuard.git"
```

The two trained models (310 kB, pickle-free) and sample data are included in the package, so no
training or dataset download is needed. Optional extras: `[api]` for the REST API, `[app]` for
the dashboard, `[plot]` for Matplotlib, `[test]` for the test suite.

```python
import aeroguard

service = aeroguard.load()
engines = aeroguard.load_sample("mixed")  # or aeroguard.read_file("my_engines.csv")
service.predict(engines)
```

To run the dashboard, API and tests from a clone:

```bash
git clone https://github.com/Sifaaurahman18/AeroGuard.git && cd AeroGuard
pip install -r requirements.txt               # exact versions used for development
```

Intel macOS has no recent PyTorch pip wheels: use `conda env create -f environment.yml`, then
`conda activate aeroguard` and `pip install -e . --no-deps`.

### 2. Dashboard

```bash
streamlit run app/streamlit_app.py
```

Open the address it prints. Start with the sample data, or upload your own file. You get a fleet
table with predictions and intervals, a chart of the predicted RUL over each engine's life, sensor
trends, and a CSV download.

### 3. REST API

```bash
uvicorn api.main:app --port 8000
```

Interactive documentation: <http://127.0.0.1:8000/docs>.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and loaded models |
| `GET /models` | Model metadata, validation metrics, library versions |
| `POST /predict` | JSON body `{"observations": [...], "regime": "auto"}` |
| `POST /predict/file` | Upload a `.txt` or `.csv` file |

```bash
curl -F "file=@src/aeroguard/assets/samples/sample_mixed.csv" http://127.0.0.1:8000/predict/file
```

### 4. Command line

```bash
python scripts/predict.py src/aeroguard/assets/samples/sample_mixed.csv
```

### Input format

One row per engine per cycle, 26 numeric values: `unit_id, cycle, setting_1..3, sensor_1..21`.
Accepted as the original C-MAPSS text format (space separated, no header) or as CSV with these
column names. Cycles must be consecutive and start at 1 or later for each engine. Examples are in
[src/aeroguard/assets/samples/](src/aeroguard/assets/samples/).

### Output

For each engine, at its last observed cycle:

| Field | Meaning |
|---|---|
| `predicted_rul` | Predicted remaining cycles |
| `lower`, `upper` | 90% prediction interval |
| `regime` | Model used: `single_condition` or `multi_condition` |
| `early_life` | True if the prediction is 100 or more: the engine shows little degradation yet, and its real RUL can be much longer than predicted |
| `warning` | Sensors outside the range seen in training |

Each engine is routed automatically. An engine that ever leaves the sea-level operating condition
goes to the multi-condition model; this rule separates all 1,416 engines in C-MAPSS correctly.

## Model performance

Deployed models: 5-seed LSTM ensembles, one per operating regime, each trained on both fault
modes. Official NASA test sets, scored once after all choices were made on training data:

| Test set | Conditions | Fault modes | RMSE | MAE | RMSE for true RUL <= 150 | Interval coverage |
|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | 13.12 | 9.72 | 13.12 | 0.96 |
| FD003 | 1 | 2 | 13.09 | 9.02 | 13.09 | 0.94 |
| FD002 | 6 | 1 | 24.71 | 15.68 | 13.62 | 0.93 |
| FD004 | 6 | 2 | 24.32 | 16.13 | 13.46 | 0.94 |

The FD002/FD004 gap comes from test engines with more than 150 remaining cycles, which the model
underestimates by design (targets are clipped during training). The interval method was revised
after inspecting the test results, so the coverages above are not unbiased. On held-out training
engines, coverage was 0.89 and 0.91 for a nominal 0.90. Full details:
[experiment log, E17](docs/experiments.md#e17-deployable-models).

### FD001 model comparison (research phase)

| Model | CV RMSE | Test RMSE | Test MAE | NASA score |
|---|---|---|---|---|
| LSTM, single seed | 16.51 | 14.25 | 10.32 | 305 |
| SVR | 18.91 | 16.47 | 12.30 | 356 |
| XGBoost | 18.49 | 16.57 | 12.36 | 388 |
| Random forest | 18.96 | 16.88 | 12.50 | 396 |
| Linear regression | 20.23 | 18.86 | 14.87 | 509 |
| Mean baseline | 43.20 | 43.07 | 35.90 | 33629 |

A single LSTM proved seed-sensitive (CV RMSE 15.3 to 20.0 across five seeds), which is why the
deployed models average five seeds.

![Model comparison](docs/figures/model_comparison.png)
![Errors of the FD001 model](docs/figures/final_errors.png)
![Predictions over engine life](docs/figures/engine_predictions.png)

## Method

```mermaid
flowchart LR
    A[Sensor history] --> B[Validation]
    B --> C{Operating regime}
    C -->|sea level only| D[Single-condition ensemble]
    C -->|six conditions| E[Multi-condition ensemble]
    D --> F[Conformal interval]
    E --> F
    F --> G[API / dashboard / CLI]
```

- **Target:** `RUL = failure cycle - current cycle`, clipped at 125 during training (E07).
- **Leakage control:** engine-grouped cross-validation; preprocessing fitted on training engines
  only; features and sequence windows use only current and past cycles (unit tested); official
  test labels never used for model choices.
- **Preprocessing:** operating-condition clustering and per-condition sensor standardization.
- **Models compared:** linear regression, random forest, XGBoost, SVR, LSTM (E04 to E10).
- **Uncertainty:** split conformal intervals from out-of-fold residuals, separate lower and upper
  quantiles per predicted-RUL range.
- **Metrics:** MAE, RMSE, NASA asymmetric score (late predictions cost more), interval coverage and
  width.

Documentation: [experiment log E01 to E17](docs/experiments.md),
[all result tables](docs/results.md), [technical decisions](docs/decisions.md),
[dataset](docs/dataset.md), [deployment](docs/deployment.md).

## Explainability

![Sensor importance](docs/figures/sensor_importance.png)
![SHAP values for XGBoost](docs/figures/shap_xgboost.png)

## Reproduce the research

Requires the conda environment (`environment.yml`). Runs CPU only; the full pipeline takes several
hours on a dual-core laptop.

```bash
python -m aeroguard.data.download                 # 12 MB, verified by MD5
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
for seed in 42 1; do
  for r in "multi_condition pooled" "multi_condition FD002" "multi_condition FD004" \
           "single_condition pooled" "single_condition FD003"; do
    python scripts/run_regimes.py $r $seed       # E16
  done
done
python scripts/build_bundles.py single_condition   # E17
python scripts/build_bundles.py multi_condition
python scripts/make_samples.py
python scripts/make_results_tables.py
python scripts/build_colab_notebook.py --execute
python scripts/log_to_mlflow.py                    # optional MLflow view
```

Seeds are fixed. Small numerical differences are possible across machines and thread counts.

## Limitations

- Simulated data only; real engines differ in sensors, noise, maintenance and failure modes.
- Long remaining lives (above about 125 cycles) are underestimated; such predictions are flagged.
- Accuracy drops with short histories (FD001 test RMSE 28.2 with only 10 cycles; E15).
- Hyperparameters were tuned on FD001 only and with small grids.
- **No research novelty is claimed.** A literature review has not been carried out.

## Future development

Literature review, longer RUL horizons (e.g. censored or survival targets), tuning on all subsets,
better handling of short histories, and publishing the package on PyPI.

## Data source and citation

NASA Prognostics Center of Excellence, via <https://zenodo.org/records/15346912> (CC-BY-4.0).

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine
Run-to-Failure Simulation", PHM08, Denver, CO, 2008.

## License

Code and trained model files: [MIT License](LICENSE). You may use, copy, modify and distribute
them, including commercially, as long as the copyright notice and license text are kept. They
come without warranty.

The models were trained on, and the bundled samples are taken from, NASA C-MAPSS (CC-BY-4.0):
keep the data citation above when you redistribute them.
