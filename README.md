<img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/hero.svg" alt="AeroGuard: the predicted remaining useful life of a simulated turbofan test engine draws itself with its 90% interval" width="100%">

[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-38d6ee?style=for-the-badge&logo=googlecolab&logoColor=white&labelColor=0c1f38)](https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-38d6ee?style=for-the-badge&logo=python&logoColor=white&labelColor=0c1f38)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-38d6ee?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=0c1f38)
[![License](https://img.shields.io/badge/license-MIT-38d6ee?style=for-the-badge&labelColor=0c1f38)](https://github.com/Sifaaurahman18/AeroGuard/blob/main/LICENSE)

**AeroGuard estimates how many operating cycles a turbofan engine has left before failure**, from
its sensor history, and says how sure it is with a 90% prediction interval. It ships as a Python
package with trained models, a Colab notebook, a web dashboard and a REST API, together with the
full research pipeline that produced the models.

> [!WARNING]
> Trained on **NASA C-MAPSS, a simulated dataset**, not real flight data. For research and
> education only; not certified or suitable for real maintenance decisions.

| | |
|---|---|
| **13.1 cycles** | test RMSE on FD001 and FD003 (single operating condition) |
| **4 of 4** | NASA test sets supported, model chosen automatically per engine |
| **0.89 to 0.91** | interval coverage on held-out engines, nominal 0.90 |
| **310 kB** | both trained models, pickle-free, CPU only |

**Contents:** [Quick start](#quick-start) · [Dashboard](#dashboard) · [REST API](#rest-api) ·
[How it works](#how-it-works) · [Results](#results) · [Model card](#model-card) ·
[Engineering](#engineering) · [Project structure](#project-structure) ·
[Reproduce](#reproduce-the-research) · [License](#license-and-citation)

## Quick start

**In the browser:** open the [Colab notebook](https://colab.research.google.com/github/Sifaaurahman18/AeroGuard/blob/main/notebooks/AeroGuard_Colab.ipynb)
and choose **Runtime > Run all**. It installs AeroGuard, predicts on sample engines, accepts your
own file, and reproduces the test results below.

**On your machine:**

```bash
pip install aeroguard
```

```python
import aeroguard

service = aeroguard.load()  # the two trained models inside the package
engines = aeroguard.load_sample("mixed")  # 8 official test engines; or aeroguard.read_file(path)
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

Engine 2 is FD001 test engine 20. Its true remaining life, from NASA's answer file, is 16 cycles.

| Output | Meaning |
|---|---|
| `predicted_rul` | Predicted remaining operating cycles at the last observed cycle |
| `lower`, `upper` | 90% prediction interval |
| `early_life` | Prediction of 100 or more: little wear visible yet, the real RUL may be much longer |
| `regime` | Model used, chosen per engine from its operating settings |
| `warning` | Sensors outside the range seen in training |

**Input format:** one row per engine per cycle, 26 numbers: `unit_id, cycle, setting_1..3,
sensor_1..21`. Accepted as a C-MAPSS text file (space separated, no header) or a CSV with these
column names. Cycles must be consecutive per engine. Samples:
[src/aeroguard/assets/samples/](https://github.com/Sifaaurahman18/AeroGuard/tree/main/src/aeroguard/assets/samples/).

Optional extras: `[app]` dashboard, `[api]` REST API, `[plot]` Matplotlib, `[test]` pytest.
Intel Macs have no recent PyTorch pip wheels: use `conda env create -f environment.yml` there.

## Dashboard

```bash
git clone https://github.com/Sifaaurahman18/AeroGuard.git && cd AeroGuard
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

<img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/dashboard.png" alt="AeroGuard dashboard: fleet table with predictions and intervals, and the predicted RUL of the most urgent engine over its life" width="100%">

Load the sample data or upload a file. The dashboard shows a fleet table you can download as CSV,
flags engines whose lower bound falls below a threshold you choose, and opens on the most urgent
engine with its predicted RUL over time and its sensor trends.

## REST API

```bash
uvicorn api.main:app --port 8000      # interactive docs: http://127.0.0.1:8000/docs
```

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Status and loaded models |
| `GET` | `/models` | Model metadata, validation metrics, library versions |
| `POST` | `/predict` | JSON body `{"observations": [...], "regime": "auto"}` |
| `POST` | `/predict/file` | Upload a `.txt` or `.csv` file |

```bash
curl -F "file=@src/aeroguard/assets/samples/sample_fd001.csv" http://127.0.0.1:8000/predict/file
```

Response for FD001 test engine 20 (184 cycles sent, values rounded):

```json
{"unit_id": 20, "cycle": 184, "predicted_rul": 15.8, "lower": 7.1, "upper": 23.9,
 "regime": "single_condition", "early_life": false, "warning": ""}
```

Invalid input is rejected with HTTP 422 and a reason, for example
`expected 26 columns, found 3` or `cycles must be consecutive, without duplicates, per engine`.
Uploads are limited to 20 MB. The API has no authentication: see the
[deployment guide](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/deployment.md) before exposing it.

The same predictions are available from the terminal:
`python scripts/predict.py src/aeroguard/assets/samples/sample_mixed.csv`.

## How it works

<img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/pipeline.svg" alt="Sensor history is validated, routed to a single-condition or multi-condition LSTM ensemble, and returned with a conformal interval" width="100%">

1. **Validation.** Columns, numeric values, missing values and gaps in the cycle count are checked
   before anything reaches a model.
2. **Routing.** An engine that ever leaves the sea-level operating condition goes to the
   multi-condition model. This rule separates all 1,416 engines in C-MAPSS without error.
3. **Prediction.** Each model is five LSTMs, trained with different random seeds and averaged. A
   single LSTM ranged from 15.3 to 20.0 RMSE across seeds in cross-validation; averaging removes
   that luck. Sensors are normalised per operating condition, and each prediction uses only the
   current and earlier cycles.
4. **Interval.** Split conformal prediction on out-of-fold errors, with separate lower and upper
   bounds for three ranges of predicted RUL: about ±9 cycles near failure, much wider early in life.

Each model is trained on both fault modes of its regime (FD001+FD003, FD002+FD004). In
cross-validation these pooled models beat single-subset models on all four subsets.

## Results

<img src="https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/assets/results.svg" alt="FD001 test RMSE: LSTM ensemble 13.12, single LSTM 14.25, SVR 16.47, XGBoost 16.57, random forest 16.88, linear regression 18.86" width="100%">

Five model families were compared on FD001 with the same engine-grouped cross-validation; a
mean-value baseline scores 43.07. Every choice was made on training data, and the official test
sets were scored afterwards. Deployed models on all four official test sets:

| Test set | Conditions | Fault modes | Engines | RMSE | MAE | RMSE, true RUL ≤ 150 | Interval coverage |
|---|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | 100 | 13.12 | 9.72 | 13.12 | 0.96 |
| FD003 | 1 | 2 | 100 | 13.09 | 9.02 | 13.09 | 0.94 |
| FD002 | 6 | 1 | 259 | 24.71 | 15.68 | 13.62 | 0.93 |
| FD004 | 6 | 2 | 248 | 24.32 | 16.13 | 13.46 | 0.94 |

**Read with care.** The FD002/FD004 gap comes from 78 engines with more than 150 cycles left,
which the model underestimates by about 50 cycles by design. Below 150 cycles all four sets are at
13.1 to 13.6. The interval method was revised after the first test results, so the coverage
column is optimistic; on held-out training engines it was 0.89 and 0.91.

<details>
<summary><b>More plots</b>: errors, engine trajectories, sensor importance, SHAP</summary>

![Errors of the FD001 research model](https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/figures/final_errors.png)
![Predictions over engine life](https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/figures/engine_predictions.png)
![Sensor importance](https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/figures/sensor_importance.png)
![SHAP values for XGBoost](https://raw.githubusercontent.com/Sifaaurahman18/AeroGuard/main/docs/figures/shap_xgboost.png)

</details>

## Model card

| | |
|---|---|
| **Task** | Regression of Remaining Useful Life, in operating cycles, with a 90% interval |
| **Intended use** | Learning, teaching and benchmarking predictive maintenance methods |
| **Out of scope** | Any decision about a real engine or aircraft |
| **Training data** | C-MAPSS training trajectories, 709 engines run to failure (simulated) |
| **Architecture** | Per regime, an average of 5 one-layer LSTMs (32 units, 50-cycle window) |
| **Target** | `failure cycle - current cycle`, clipped at 125 during training |
| **Evaluation** | 5-fold engine-grouped cross-validation, then the official NASA test sets once |
| **Known weaknesses** | Long remaining lives underestimated; short histories less accurate (FD001 RMSE 28.2 with 10 cycles); trained only on C-MAPSS sensors and fault modes |

## Engineering

- **No data leakage.** Engine-grouped folds; scalers fitted on training engines only; tests check
  that features and sequence windows never use future cycles or other engines.
- **Tested.** 53 automated tests: data parsing, labels, features, folds, metrics, intervals,
  model files, routing, input validation, API and dashboard.
- **Portable models.** Stored as JSON plus NumPy arrays and loaded without pickle, so a model file
  cannot run code. Predictions are identical to the trained objects on all 104,897 test rows.
- **Checked on two environments.** The development versions, and the oldest supported ones
  installed from the wheel (numpy 1.26, pandas 2.2, scikit-learn 1.6, PyTorch 2.4): predictions
  agree within 0.000004 cycles.
- **Reproducible.** Fixed seeds, every result table generated from files, 17 documented
  experiments with objective, hypothesis, method, results and limitations.

## Project structure

```text
src/aeroguard/          installable package
  assets/               trained models (model.json + weights.npz) and sample data
  data/                 C-MAPSS loading, validation and download
  features/             RUL labels, per-condition normalisation, causal features
  models/               classical pipeline, LSTM, ensembles
  evaluation/           metrics, engine-grouped validation, conformal intervals
  inference/            routing service, input checks, portable model files
api/                    FastAPI application
app/                    Streamlit dashboard
notebooks/              Colab notebook and data exploration
scripts/                experiments E01 to E17, model building, figures
tests/                  pytest suite
docs/                   experiment log, results, decisions, dataset, deployment
```

## Reproduce the research

<details>
<summary>Full pipeline: CPU only, several hours on a dual-core laptop</summary>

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

Documentation: [experiment log E01 to E17](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/experiments.md) ·
[all result tables](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/results.md) · [technical decisions](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/decisions.md) ·
[dataset](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/dataset.md) · [deployment](https://github.com/Sifaaurahman18/AeroGuard/blob/main/docs/deployment.md) · [changelog](https://github.com/Sifaaurahman18/AeroGuard/blob/main/CHANGELOG.md)

## Limitations

- Simulated data only: real engines differ in sensors, noise, maintenance and failure modes.
- Remaining lives above about 125 cycles are underestimated; such predictions are flagged.
- Hyperparameters were tuned on FD001 only, with small grids.
- The Colab notebook has been executed end to end locally, not yet on Colab itself.
- No research novelty is claimed: no literature review has been carried out.

## License and citation

Code and trained model files: [MIT License](https://github.com/Sifaaurahman18/AeroGuard/blob/main/LICENSE), Copyright (c) 2026 Sifa Aurahman.

The models were trained on, and the samples are taken from, NASA C-MAPSS (CC-BY-4.0), via
<https://zenodo.org/records/15346912>. Please cite it when you use or redistribute them:

> A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft
> Engine Run-to-Failure Simulation", Proc. 1st International Conference on Prognostics and Health
> Management (PHM08), Denver, CO, 2008.
