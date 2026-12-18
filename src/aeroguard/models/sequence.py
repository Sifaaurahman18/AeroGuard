"""Compact LSTM regressor sharing the preprocessing of :class:`RULModel`."""

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from aeroguard.features import add_rul
from aeroguard.models.pipeline import RULModel


def window_index(units: np.ndarray, window: int) -> np.ndarray:
    """Row indices of the ``window`` cycles ending at each row, never crossing engines.

    Rows must be grouped by engine in cycle order. Short histories repeat the first cycle.
    """
    positions = np.arange(len(units))
    is_start = np.r_[True, units[1:] != units[:-1]]
    start = np.maximum.accumulate(np.where(is_start, positions, 0))
    return np.maximum(positions[:, None] - np.arange(window - 1, -1, -1), start[:, None])


class _Network(nn.Module):
    def __init__(self, n_features: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.head(output[:, -1]).squeeze(-1)


class LSTMRULModel(RULModel):
    """Early stopping uses engines split off from the data given to ``fit``."""

    def __init__(
        self,
        cap: int | None = 125,
        n_conditions: int = 1,
        window: int = 30,
        hidden: int = 32,
        dropout: float = 0.2,
        learning_rate: float = 3e-3,
        max_epochs: int = 40,
        patience: int = 6,
        batch_size: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__(None, "raw", cap, n_conditions, window, None, seed)
        self.hidden = hidden
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size

    def fit(self, frame: pd.DataFrame) -> "LSTMRULModel":
        frame = frame.reset_index(drop=True)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        units = frame["unit_id"].unique()
        stop_units = rng.choice(units, size=max(1, round(0.15 * len(units))), replace=False)
        is_stop = frame["unit_id"].isin(stop_units).to_numpy()

        # Preprocessing statistics come from the gradient-training engines only.
        fit_rows = frame[~is_stop]
        self.normalizer_ = self._new_normalizer().fit(fit_rows)
        features = self._features(fit_rows)
        self.columns_ = list(features.columns[features.std() > 1e-8])
        self.scaler_ = self._new_scaler().fit(features[self.columns_].to_numpy())

        x = torch.from_numpy(self.matrix(frame).astype(np.float32))
        target = add_rul(frame, self.cap).to_numpy(dtype=np.float32)
        self.target_scale_ = float(target[~is_stop].max())
        y = torch.from_numpy(target / self.target_scale_)
        index = torch.from_numpy(window_index(frame["unit_id"].to_numpy(), self.window))
        train_rows = np.flatnonzero(~is_stop)
        stop_rows = torch.from_numpy(np.flatnonzero(is_stop))

        network = _Network(x.shape[1], self.hidden, self.dropout)
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        best, best_state, waited = np.inf, None, 0
        for epoch in range(self.max_epochs):
            network.train()
            order = torch.from_numpy(rng.permutation(train_rows))
            for batch in order.split(self.batch_size):
                optimizer.zero_grad()
                loss = loss_fn(network(x[index[batch]]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
            network.eval()
            with torch.no_grad():
                stop_loss = loss_fn(network(x[index[stop_rows]]), y[stop_rows]).item()
            if stop_loss < best - 1e-5:
                best, best_state, waited = stop_loss, copy.deepcopy(network.state_dict()), 0
                self.best_epoch_ = epoch + 1
            else:
                waited += 1
                if waited >= self.patience:
                    break
        network.load_state_dict(best_state)
        self.network_ = network.eval()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        frame = frame.reset_index(drop=True)
        x = torch.from_numpy(self.matrix(frame).astype(np.float32))
        index = torch.from_numpy(window_index(frame["unit_id"].to_numpy(), self.window))
        with torch.no_grad():
            out = torch.cat([self.network_(x[rows]) for rows in index.split(2048)])
        return np.clip(out.numpy() * self.target_scale_, 0.0, None)
