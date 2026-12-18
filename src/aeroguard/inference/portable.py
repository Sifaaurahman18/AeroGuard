"""Pickle-free model files: ``model.json`` (structure, metadata) plus ``weights.npz`` (arrays).

Loading uses ``numpy.load(..., allow_pickle=False)`` and ``json``, so a model file cannot run
code, and it does not depend on the scikit-learn or pandas version that trained it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aeroguard.evaluation.conformal import AsymmetricConformalInterval
from aeroguard.features import ConditionNormalizer
from aeroguard.models import EnsembleRULModel
from aeroguard.models.pipeline import ArrayScaler
from aeroguard.models.sequence import LSTMRULModel, _Network

FORMAT_VERSION = 1
SPEC_FILE = "model.json"
WEIGHTS_FILE = "weights.npz"


def _members(model) -> list[LSTMRULModel]:
    members = getattr(model, "members_", [model])
    if not all(isinstance(m, LSTMRULModel) for m in members):
        raise TypeError("only LSTM models and ensembles of them can be exported")
    return members


def export_bundle(bundle: dict, directory: Path | str) -> Path:
    """Write a trained bundle (model, interval, sensor_range, metadata) to ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    interval = bundle["interval"]
    if not isinstance(interval, AsymmetricConformalInterval):
        raise TypeError("only asymmetric conformal intervals can be exported")

    arrays: dict[str, np.ndarray] = {}
    members = []
    for i, member in enumerate(_members(bundle["model"])):
        prefix = f"member{i}."
        normalizer = member.normalizer_
        arrays[prefix + "normalizer_mean"] = normalizer.mean_
        arrays[prefix + "normalizer_scale"] = normalizer.scale_
        if normalizer.n_conditions > 1:
            centers = getattr(normalizer, "centers_", None)
            if centers is None:
                centers = normalizer.kmeans_.cluster_centers_
            arrays[prefix + "normalizer_centers"] = np.asarray(centers, dtype=float)
        arrays[prefix + "scaler_mean"] = np.asarray(member.scaler_.mean_, dtype=float)
        arrays[prefix + "scaler_scale"] = np.asarray(member.scaler_.scale_, dtype=float)
        for name, tensor in member.network_.state_dict().items():
            arrays[prefix + "network." + name] = tensor.detach().cpu().numpy()
        members.append(
            {
                "columns": list(member.columns_),
                "n_conditions": normalizer.n_conditions,
                "window": member.window,
                "hidden": member.hidden,
                "dropout": member.dropout,
                "cap": member.cap,
                "seed": member.seed,
                "target_scale": member.target_scale_,
            }
        )
    arrays["interval.q_lower"] = interval.q_lower_
    arrays["interval.q_upper"] = interval.q_upper_
    sensor_range = bundle["sensor_range"]
    arrays["sensor_range.min"] = sensor_range.loc["min"].to_numpy(dtype=float)
    arrays["sensor_range.max"] = sensor_range.loc["max"].to_numpy(dtype=float)

    spec = {
        "format_version": FORMAT_VERSION,
        "architecture": "lstm_ensemble",
        "members": members,
        "interval": {"alpha": interval.alpha, "edges": list(interval.edges)},
        "sensor_columns": list(sensor_range.columns),
        "metadata": bundle["metadata"],
    }
    (directory / SPEC_FILE).write_text(json.dumps(spec, indent=2) + "\n")
    np.savez_compressed(directory / WEIGHTS_FILE, **arrays)
    return directory


def load_bundle(directory: Path | str) -> dict:
    """Rebuild a bundle written by :func:`export_bundle`."""
    directory = Path(directory)
    spec = json.loads((directory / SPEC_FILE).read_text())
    if spec.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported model format {spec.get('format_version')!r}")
    with np.load(directory / WEIGHTS_FILE, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}

    members = []
    for i, info in enumerate(spec["members"]):
        prefix = f"member{i}."
        member = LSTMRULModel(
            cap=info["cap"],
            n_conditions=info["n_conditions"],
            window=info["window"],
            hidden=info["hidden"],
            dropout=info["dropout"],
            seed=info["seed"],
        )
        normalizer = ConditionNormalizer(info["n_conditions"], info["seed"])
        normalizer.mean_ = arrays[prefix + "normalizer_mean"]
        normalizer.scale_ = arrays[prefix + "normalizer_scale"]
        if info["n_conditions"] > 1:
            normalizer.centers_ = arrays[prefix + "normalizer_centers"]
        member.normalizer_ = normalizer
        member.columns_ = list(info["columns"])
        member.scaler_ = ArrayScaler(
            arrays[prefix + "scaler_mean"], arrays[prefix + "scaler_scale"]
        )
        member.target_scale_ = float(info["target_scale"])
        network = _Network(len(member.columns_), info["hidden"], info["dropout"])
        state = {
            name[len(prefix + "network.") :]: torch.from_numpy(values.copy())
            for name, values in arrays.items()
            if name.startswith(prefix + "network.")
        }
        network.load_state_dict(state)
        member.network_ = network.eval()
        members.append(member)

    if len(members) == 1:
        model = members[0]
    else:
        model = EnsembleRULModel(members)
        model.members_ = members
    interval = AsymmetricConformalInterval(
        spec["interval"]["alpha"], tuple(spec["interval"]["edges"])
    )
    interval.q_lower_ = arrays["interval.q_lower"]
    interval.q_upper_ = arrays["interval.q_upper"]
    sensor_range = pd.DataFrame(
        [arrays["sensor_range.min"], arrays["sensor_range.max"]],
        index=["min", "max"],
        columns=spec["sensor_columns"],
    )
    return {
        "model": model,
        "interval": interval,
        "sensor_range": sensor_range,
        "metadata": spec["metadata"],
    }
