"""Create and execute notebooks/01_data_exploration.ipynb (training data only)."""

import nbformat as nbf
from nbclient import NotebookClient

from aeroguard.config import ROOT

SETUP = """\
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from aeroguard.config import DATA_DIR, FIGURES_DIR, RESULTS_DIR
from aeroguard.data import load_trajectories
from aeroguard.data.loader import SENSOR_COLUMNS, SETTING_COLUMNS
from aeroguard.features import add_rul

train = load_trajectories(DATA_DIR / "train_FD001.txt")
sensors = list(SENSOR_COLUMNS)
train.shape"""

LIFE = """\
life = train.groupby("unit_id")["cycle"].max()
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(life, bins=20)
ax.set(xlabel="Cycles to failure", ylabel="Engines", title="FD001 training engine lifetimes")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_lifetimes.png", dpi=120)
life.describe().round(1)"""

SUMMARY = """\
rul = add_rul(train)
summary = train[[*SETTING_COLUMNS, *sensors]].agg(["mean", "std", "nunique"]).T
summary["spearman_with_rul"] = train[[*SETTING_COLUMNS, *sensors]].corrwith(rul, method="spearman")
summary.to_csv(RESULTS_DIR / "e01_sensor_summary.csv")
constant = [c for c in sensors if train[c].nunique() == 1]
near_constant = [c for c in sensors if 1 < train[c].nunique() <= 2]
print("constant sensors:", constant)
print("two-valued sensors:", near_constant)
summary.round(3)"""

TRENDS = """\
informative = [c for c in sensors if train[c].nunique() > 2]
fig, axes = plt.subplots(5, 3, figsize=(12, 13))
for ax, sensor in zip(axes.flat, informative, strict=False):
    for unit in [1, 2, 3, 4, 5]:
        engine = train[train["unit_id"] == unit]
        ax.plot(rul[engine.index], engine[sensor], lw=0.7)
    ax.set_title(sensor)
    ax.invert_xaxis()
for ax in axes.flat[len(informative) :]:
    ax.remove()
fig.suptitle("Sensor readings against RUL (five engines; failure is on the right)")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_sensor_trends.png", dpi=110)"""

CORR = """\
corr = train[informative].corr()
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title("Pearson correlation between informative sensors")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "eda_correlation.png", dpi=110)
pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
pairs[pairs.abs() > 0.8].sort_values(key=abs, ascending=False).round(3)"""

notebook = nbf.v4.new_notebook()
notebook.cells = [
    nbf.v4.new_markdown_cell(
        "# E01: Data exploration (FD001 training set)\n\n"
        "Simulated data. The official test set is deliberately not opened here."
    ),
    nbf.v4.new_code_cell(SETUP),
    nbf.v4.new_markdown_cell("## Engine lifetimes"),
    nbf.v4.new_code_cell(LIFE),
    nbf.v4.new_markdown_cell("## Sensor variability and monotonic relation with RUL"),
    nbf.v4.new_code_cell(SUMMARY),
    nbf.v4.new_markdown_cell("## Degradation trends"),
    nbf.v4.new_code_cell(TRENDS),
    nbf.v4.new_markdown_cell("## Redundancy between sensors"),
    nbf.v4.new_code_cell(CORR),
]
NotebookClient(notebook, timeout=120, resources={"metadata": {"path": str(ROOT)}}).execute()
# Warnings carry local file paths; keep them out of the committed notebook.
for cell in notebook.cells:
    if cell.cell_type == "code":
        cell.outputs = [o for o in cell.outputs if o.get("name") != "stderr"]
nbf.write(notebook, ROOT / "notebooks" / "01_data_exploration.ipynb")
for cell in notebook.cells:
    for output in cell.get("outputs", []):
        print(output.get("text") or output.get("data", {}).get("text/plain", ""))
