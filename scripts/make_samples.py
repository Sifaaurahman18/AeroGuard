"""Write small sample inputs for the dashboard and API from the official test files.

C-MAPSS is CC-BY-4.0 (NASA PCoE); the samples keep that attribution in their README.md.
"""

import pandas as pd

from aeroguard.config import DATA_DIR, SAMPLES_DIR
from aeroguard.data import load_trajectories

OUT = SAMPLES_DIR
PICKS = {"FD001": [1, 20, 34, 76, 100], "FD004": [2, 15, 40]}

frames = []
for subset, units in PICKS.items():
    frame = load_trajectories(DATA_DIR / f"test_{subset}.txt")
    part = frame[frame["unit_id"].isin(units)].copy()
    part.to_csv(OUT / f"sample_{subset.lower()}.csv", index=False)
    frames.append(part.assign(unit_id=part["unit_id"] + 1000 * len(frames)))

# Renumber 1..N so engines from both subsets can share one file.
mixed = pd.concat(frames, ignore_index=True)
mixed["unit_id"] = mixed.groupby("unit_id", sort=False).ngroup() + 1
mixed.to_csv(OUT / "sample_mixed.csv", index=False)
print({p.name: p.stat().st_size for p in OUT.glob("*.csv")})
