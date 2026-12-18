"""E10: LSTM configurations, scored with the same engine folds as the classical models."""

import json

import torch

from aeroguard.config import DATA_DIR, RESULTS_DIR
from aeroguard.data import load_trajectories
from aeroguard.evaluation.validation import cross_validate
from aeroguard.models.sequence import LSTMRULModel
from aeroguard.tracking import record

CONFIGS = [
    {"hidden": 32, "window": 30, "cap": 125},
    {"hidden": 64, "window": 30, "cap": 125},
    {"hidden": 32, "window": 50, "cap": 125},
    {"hidden": 32, "window": 30, "cap": None},
]

torch.set_num_threads(2)
train = load_trajectories(DATA_DIR / "train_FD001.txt")
rows = []
for config in CONFIGS:
    metrics = cross_validate(lambda c=config: LSTMRULModel(**c), train, n_jobs=1).metrics
    print(
        config, f"rmse={metrics['rmse']:.2f} seconds/fold={metrics['fit_seconds']:.0f}", flush=True
    )
    rows.append({"run": f"lstm {config}", "model": "lstm", "params": json.dumps(config), **metrics})
record("e10_lstm", rows)
best = min(range(len(rows)), key=lambda i: rows[i]["rmse"])
selected = {**CONFIGS[best], "cv_rmse": rows[best]["rmse"]}
(RESULTS_DIR / "selected_lstm.json").write_text(json.dumps(selected, indent=2))
