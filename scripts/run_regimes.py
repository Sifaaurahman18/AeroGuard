"""E16: specialist versus pooled models for each operating regime (training data only).

    python scripts/run_regimes.py <regime> <training> <seed>   # training: pooled or a subset

Uses the FD001-selected LSTM configuration. Validation engines are always held out by engine.
Results per validation subset are written to experiments/results/e16_regimes_<...>.csv and the
out-of-fold cuts to experiments/results/final/oof_<regime>_<training>.csv.
"""

import json
import sys

import torch

from aeroguard.config import DATA_DIR, EVAL_HORIZON, RESULTS_DIR
from aeroguard.data import load_trajectories
from aeroguard.evaluation.metrics import regression_report
from aeroguard.evaluation.validation import cross_validate
from aeroguard.factory import selected_config
from aeroguard.models.sequence import LSTMRULModel
from aeroguard.regimes import N_REGIME_CONDITIONS, pooled_training_data
from aeroguard.tracking import record

regime, training, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1)
config = selected_config("lstm")
if training == "pooled":
    frame = pooled_training_data(regime)
else:
    frame = load_trajectories(DATA_DIR / f"train_{training}.txt").assign(subset=training)

n_conditions = N_REGIME_CONDITIONS[regime]
result = cross_validate(
    lambda: LSTMRULModel(n_conditions=n_conditions, seed=seed, **config), frame, n_jobs=1
)
subset_of_unit = frame.groupby("unit_id")["subset"].first()
cuts = result.cuts.assign(subset=result.cuts["unit_id"].map(subset_of_unit))
cuts.to_csv(RESULTS_DIR / "final" / f"oof_{regime}_{training}_seed{seed}.csv", index=False)


rows = []
for subset, part in cuts.groupby("subset"):
    near = part[part["rul"] <= EVAL_HORIZON]
    rows.append(
        {
            "run": f"{regime} {training} seed {seed} on {subset}",
            "regime": regime,
            "training": training,
            "seed": seed,
            "validated_on": subset,
            "config": json.dumps(config),
            **regression_report(near["rul"], near["prediction"]),
        }
    )
    print(f"{rows[-1]['run']:45s} rmse={rows[-1]['rmse']:.2f}", flush=True)
record(f"e16_regimes_{regime}_{training}_seed{seed}", rows)
