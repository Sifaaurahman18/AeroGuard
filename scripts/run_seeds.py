"""E10b: seed sensitivity of the selected LSTM configuration (FD001 CV).

    python scripts/run_seeds.py <seed>   # writes experiments/results/final/oof_lstm_seed<seed>.csv

Seed 42 is the run from ``run_final.py`` (oof_lstm.csv). Folds and truncation cuts do not depend
on the model seed, so out-of-fold predictions of different seeds can be averaged cut by cut.
"""

import sys

import torch

from aeroguard.config import DATA_DIR, RESULTS_DIR
from aeroguard.data import load_trajectories
from aeroguard.evaluation.validation import cross_validate
from aeroguard.factory import selected_config
from aeroguard.models.sequence import LSTMRULModel

seed = int(sys.argv[1])
torch.set_num_threads(1)
train = load_trajectories(DATA_DIR / "train_FD001.txt")
config = selected_config("lstm")
result = cross_validate(lambda: LSTMRULModel(seed=seed, **config), train, n_jobs=1)
result.cuts.to_csv(RESULTS_DIR / "final" / f"oof_lstm_seed{seed}.csv", index=False)
print(f"seed {seed}: rmse={result.metrics['rmse']:.2f} mae={result.metrics['mae']:.2f}")
