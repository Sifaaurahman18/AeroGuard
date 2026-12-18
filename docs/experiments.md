# Experiment log

Full tables: [results.md](results.md) (generated from `experiments/results/*.csv`).

Hypotheses were written down together with this log, not pre-registered before the runs.

## Common protocol

- Data: simulated NASA C-MAPSS. Model development uses **FD001 training engines only**.
- Validation: 5-fold `GroupKFold` by engine. All preprocessing is fitted inside the training fold.
- Each validation engine is scored at 10 random truncation cycles (seed 42) against the true,
  uncapped RUL, restricted to RUL <= 150 cycles. `rmse_all_cuts` reports the unrestricted value.
- The 150-cycle horizon is a judgement call. The range of the official FD001 test RUL values
  (7 to 145) had been printed during the Phase 1 integrity check, so the choice cannot be
  claimed to be blind to it.
- Metrics: MAE, RMSE, and the PHM08 NASA score with `d = predicted - true`
  (`exp(-d/13) - 1` if `d < 0`, else `exp(d/10) - 1`, summed; late predictions cost more).
- Selection is sequential per classical model: E06, then E07, E09, E08.

## E01: Data exploration
- **Objective:** understand lifetimes, sensor variability and redundancy.
- **Hypothesis:** some sensors carry no information.
- **Method:** [notebook](../notebooks/01_data_exploration.ipynb) on FD001 training data.
- **Results:** lifetimes 128 to 362 cycles (median 199). Sensors 1, 5, 10, 16, 18, 19 are
  constant and sensor 6 takes two values. Strongest Spearman correlation with RUL: sensor 11
  (-0.72), 4 (-0.70), 12 (+0.69). Sensors 9 and 14 correlate at 0.96.
- **Limitations:** pooled correlations hide engine-to-engine differences.

## E02: Preprocessing
- **Objective:** leakage-free scaling that also handles multiple operating conditions.
- **Hypothesis:** per-condition normalization is needed when conditions vary.
- **Method:** K-means on the operating settings, sensor z-score within each cluster, constant
  columns dropped, then feature standardization; all fitted on training engines.
- **Results:** see E13 (FD002 CV RMSE 18.53 without and 16.90 with six conditions).
- **Limitations:** the number of conditions is taken from the dataset readme.

## E03: RUL labels
- **Objective:** linear and capped targets. `RUL = last cycle - current cycle`, optionally
  `min(RUL, cap)`. Tested by unit tests. The cap is chosen in E07.

## E04: Baselines
- **Hypothesis:** sensors carry much more information than the average RUL.
- **Results:** mean predictor RMSE 43.20; linear regression (raw features, cap 125) 23.08.

## E05: Classical model comparison
- **Hypothesis:** nonlinear models beat linear regression.
- **Results (default settings):** random forest 20.37, XGBoost 20.48, SVR 21.23, linear 23.08.
- **Limitations:** SVR trains on every 4th row for speed.

## E06: Hyperparameter optimization
- **Method:** small grids (random forest 4, XGBoost 12, SVR 12 candidates).
- **Selected:** random forest `min_samples_leaf=5, max_features=sqrt`; XGBoost
  `max_depth=2, learning_rate=0.05, n_estimators=500`; SVR `C=50, epsilon=10, gamma=scale`.
- **Limitations:** grids are coarse, some optima sit on a grid edge (SVR C), and the same folds
  are used for selection and reporting, so CV scores are optimistic.

## E07: RUL clipping
- **Hypothesis:** clipping improves generalization and 125 is not necessarily optimal.
- **Results:** 115 had the lowest RMSE for all four classical models, nearly tied with 125.
  No clipping was clearly worst (25.1 to 33.5).
- **Interpretation:** early-life degradation is barely observable, so an unclipped linear target
  asks the model to predict something the sensors do not show.
- **Limitations:** the preference depends on the 150-cycle evaluation horizon.

## E08: Feature selection
- **Hypothesis:** dropping weak features improves accuracy.
- **Method:** keep the top k features by |Spearman| with RUL, computed on training folds.
- **Results:** not supported. Using all non-constant features was best or within 0.04 RMSE.

## E09: Feature engineering
- **Hypothesis:** causal history features help.
- **Results:** supported. For all four classical models, `trend` < `rolling` < `raw` in RMSE
  (XGBoost 18.49, 18.98, 20.33).

## E10: LSTM
- **Hypothesis:** a compact sequence model can match the classical models.
- **Method:** one LSTM layer, settings, sensors and cycle as inputs, early stopping on 15% of the
  training engines of each fold. Four configurations.
- **Results:** hidden 32, window 50, cap 125 gave CV RMSE 16.51, ahead of XGBoost (18.49).
- **Limitations:** the margin (2.0) is close to the fold-to-fold spread (1.9); few
  configurations; caps other than 125 and none were not tried; one random seed.

## E10b: Seed sensitivity and ensembles
- **Objective:** check whether the LSTM result depends on the random seed.
- **Method:** the selected configuration with seeds 42, 1, 2, 3, 4 on identical folds and cuts;
  out-of-fold predictions averaged cut by cut.
- **Results:** single-seed CV RMSE 16.51, 15.70, 16.59, 20.01, 15.29 (mean 16.82, std 1.87).
  Five-seed mean 15.53; median 15.39; three seeds 15.41; LSTM ensemble averaged with XGBoost 16.06.
- **Interpretation:** a single LSTM is unstable: its worst seed is worse than XGBoost (18.49).
  Averaging seeds removes most of that risk. The deployed models average all five seeds rather
  than keeping the best seed, which would select on noise.
- **Limitations:** the ensemble variants were compared on the same cuts used to report them.

## E11: Explainability
- **Method:** sensor permutation importance for the final model on one held-out fold, and
  TreeSHAP for XGBoost on a 2,000-row sample of training data.
- **Results:** LSTM relies most on sensors 12, 4 and 13. XGBoost relies most on `cycle`, the
  rolling mean of sensor 3, and sensor 11.
- **Limitations:** correlated sensors share or hide importance. Permutation importance covered
  sensors only, not `cycle`. Reliance on `cycle` reflects the lifetime distribution of this
  simulated fleet and may not transfer. None of this is causal.

## E12: Uncertainty
- **Method:** conformal intervals from out-of-fold residuals, with a separate quantile for
  predicted RUL < 50, 50 to 100, and >= 100.
- **Results (LSTM, FD001 test):** nominal 90% covered 96% (mean width 52.9 cycles); nominal 80%
  covered 90% (43.0). By true RUL band, 90% coverage was 0.97, 0.97 and 0.94
  (`experiments/results/e12_coverage_by_rul_band.csv`).
- **Interpretation:** intervals are conservative on the test set.
- **Limitations:** residuals come from fold models trained on 80% of engines, and calibration
  cuts are not distributed like the test cuts, so there is no formal coverage guarantee.
  Intervals do not contain the truth for very early life (RUL well above 150).

## E13: Other subsets and transfer
- **Hypothesis:** condition normalization, and refitting it on unlabeled target data, improves
  transfer.
- **Method:** the FD001-selected LSTM configuration, trained on each subset and tested on all four
  official test sets. No re-tuning.
- **Results:** within-subset test RMSE: FD001 14.25, FD002 25.58, FD003 14.40, FD004 25.87.
  FD001 to FD002 gives 46.32. Target statistics helped in some pairs (FD001 to FD003: 47.80 to
  31.61) but hurt in most (FD001 to FD002: 46.32 to 61.53).
- **Interpretation:** the adaptation hypothesis is **not generally supported**.
- **Limitations:** FD002 and FD004 are not tuned; one seed.

## E14: Final evaluation
- **Method:** model chosen by CV RMSE only (LSTM), then all models retrained on all FD001 training
  engines and evaluated once on the official test set.
- **Results:** LSTM test RMSE 14.25, MAE 10.32, NASA score 305. SVR 16.47, XGBoost 16.57,
  random forest 16.88, linear 18.86, mean 43.07.
- **Limitations:** 100 test engines. Training times were measured while other processes ran and
  are not a benchmark.

## E15: Inference and robustness
- **Method:** input validation tests, plus perturbed FD001 test inputs.
- **Results:** RMSE 14.25 clean; 14.54 with sensor noise of 0.25 training std; 16.42 at 0.5 std;
  15.7 to 16.0 with one key sensor stuck; 20.86 with only the last 30 cycles; 28.20 with 10.
- **Interpretation:** short histories are the main failure case.
- **Limitations:** synthetic perturbations; out-of-range checks only warn.

## E16: Specialist versus pooled models per operating regime
- **Objective:** a model that works without knowing the fault mode of an engine.
- **Hypothesis:** pooling the subsets of one regime (FD001+FD003; FD002+FD004) is at least as
  accurate as a model trained on a single subset.
- **Method:** engines are routed by regime: an engine that ever leaves the sea-level condition is
  multi-condition. This rule separates all 1,416 engines of the dataset. The FD001-selected LSTM
  configuration, 5-fold engine-grouped CV, seeds 42 and 1, results split by subset of the
  validation engine. Training data only.
- **Results (mean CV RMSE of two seeds):** FD001 16.11 specialist vs 14.68 pooled; FD002 17.11 vs
  16.24; FD003 19.50 vs 15.26; FD004 17.64 vs 15.92.
- **Interpretation:** supported. Pooling was better on every subset, so the deployed models are
  pooled per regime.
- **Limitations:** two seeds; the configuration was not re-tuned for pooled data; pooled and
  specialist runs use different fold assignments and truncation points.

## E17: Deployable models
- **Objective:** models anyone can use without knowing the subset or fault mode.
- **Method:** per regime, a 5-seed LSTM ensemble trained on the pooled training engines
  (D005, D006). Training took 440 s (single condition) and 658 s (multi condition) on the i3,
  with both builds running at once. CV metrics are the two-seed out-of-fold ensemble (E16 runs).
  Official test sets were scored once for reporting.
- **Results:**

  | Subset | CV RMSE | Test RMSE | Test MAE | NASA score | Test RMSE, true RUL <= 150 |
  |---|---|---|---|---|---|
  | FD001 | 14.04 | 13.12 | 9.72 | 248 | 13.12 |
  | FD003 | 14.55 | 13.09 | 9.02 | 342 | 13.09 |
  | FD002 | 15.77 | 24.71 | 15.68 | 6552 | 13.62 |
  | FD004 | 15.26 | 24.32 | 16.13 | 3785 | 13.46 |

- **Diagnosis of the FD002/FD004 gap** (`experiments/results/e17_test_breakdown.csv`): 36 FD002
  and 42 FD004 test engines have a true RUL above 150, which the CV metric excludes and a model
  trained on targets clipped at 125 cannot predict. On those engines RMSE was 57.0 and 51.0, with
  predictions about 50 cycles too low (early, the safer direction). Below 150 cycles all four
  subsets have test RMSE 13.1 to 13.6.
- **Interval change (post hoc):** the first bundles used the symmetric E12 intervals, calibrated on
  RUL <= 150. Their FD002/FD004 test coverage was 0.80/0.78 (nominal 0.90), and 0.06/0.07 for
  engines with RUL above 150. Seeing that test breakdown, the intervals were replaced by
  asymmetric conformal intervals calibrated on all truncation points. The models were not
  changed. Because the change was informed by the test set, the test coverages below are not
  unbiased; the held-out-engine check on training data is the primary evidence.

  | Regime | Coverage, held-out training engines | Test coverage (post hoc) | Mean width |
  |---|---|---|---|
  | Single condition | 0.89 | FD001 0.96, FD003 0.94 | 89.6 to 96.6 |
  | Multi condition | 0.91 | FD002 0.93, FD004 0.94 | 88.9 to 99.7 |

  Width depends strongly on the prediction: about +-9 cycles below a predicted RUL of 50, about
  -21 to -26 / +30 to +37 between 50 and 100, and an upper bound 134 to 146 cycles higher above 100.
  Predictions of 100 or more are flagged `early_life`.
- **Limitations:** long remaining lives remain underestimated by design. The held-out-engine
  coverage check splits engines only once. The ensemble is calibrated with two-seed residuals,
  which are slightly larger than five-seed residuals, so intervals are expected to be a little
  conservative.
