"""Create (and optionally execute) notebooks/AeroGuard_Colab.ipynb.

    python scripts/build_colab_notebook.py            # write the notebook without outputs
    python scripts/build_colab_notebook.py --execute  # also run it here and keep the outputs

The repository URL is read from pyproject.toml ([project.urls] Repository).
"""

import sys
import tomllib
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "AeroGuard_Colab.ipynb"
project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
REPO = project["urls"]["Repository"].rstrip("/")
GITHUB_PATH = REPO.removeprefix("https://github.com/")
COLAB_URL = (
    f"https://colab.research.google.com/github/{GITHUB_PATH}/blob/main/notebooks/{NOTEBOOK.name}"
)

INTRO = f"""\
# AeroGuard ML: Remaining Useful Life prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})

Predict how many operating cycles a turbofan engine has left, with a 90% prediction interval.

> **Simulated data, research and education only.** The models are trained on NASA C-MAPSS,
> produced by an engine simulator. Not for real maintenance decisions.

This notebook installs AeroGuard from GitHub (about a minute), predicts on sample engines,
lets you upload your own file, and reproduces the official test results. A CPU runtime is
enough; no GPU and no API key are needed."""

INSTALL = f"""\
import importlib.util

if importlib.util.find_spec("aeroguard") is None:
    %pip install -q "aeroguard-ml[plot] @ git+{REPO}.git\""""

LOAD = """\
import aeroguard

service = aeroguard.load()  # the two models shipped with the package
for regime, info in service.metadata().items():
    print(f"{regime}: {info['model']}, trained on {', '.join(info['trained_on'])}")"""

PREDICT = """\
engines = aeroguard.load_sample("mixed")  # 8 official test engines, 26 columns per cycle
print(engines.shape)
predictions = service.predict(engines)
predictions.round(1)"""

PLOT = """\
import matplotlib.pyplot as plt

unit = 6
history = service.trajectory(engines, unit)
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.fill_between(
    history["cycle"], history["lower"], history["upper"], alpha=0.25, label="90% interval"
)
ax.plot(history["cycle"], history["predicted_rul"], label="predicted RUL")
ax.set(xlabel="cycle", ylabel="remaining cycles", title=f"Engine {unit}")
ax.legend()
plt.show()"""

UPLOAD_MD = """\
## Your own data

One row per engine per cycle with 26 numbers: `unit_id, cycle, setting_1..3, sensor_1..21`,
either as a C-MAPSS text file (space separated, no header) or as a CSV with these column names.
Set `UPLOAD = True` and run the cell to choose a file."""

UPLOAD = """\
UPLOAD = False

if UPLOAD:
    from google.colab import files

    uploaded = files.upload()
    name, content = next(iter(uploaded.items()))
    mine = aeroguard.inference.read_observations(content, name)
    display(service.predict(mine).round(1))"""

REPRODUCE_MD = """\
## Reproduce the official test results

Downloads NASA C-MAPSS (12 MB, checksum verified) and scores every official test engine.
Each engine is routed to a model automatically; no subset names are given to the models."""

REPRODUCE = """\
import pandas as pd

from aeroguard.data import load_rul, load_trajectories
from aeroguard.data.download import download_cmapss
from aeroguard.evaluation.metrics import mpiw, picp, regression_report

folder = download_cmapss("data")
rows = []
for subset in ["FD001", "FD002", "FD003", "FD004"]:
    test = load_trajectories(folder / f"test_{subset}.txt")
    truth = load_rul(folder / f"RUL_{subset}.txt")
    result = service.predict(test).set_index("unit_id")
    y = truth.loc[result.index]
    metrics = regression_report(y, result["predicted_rul"])
    rows.append(
        {
            "subset": subset,
            "engines": len(result),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "interval_coverage": picp(y, result["lower"], result["upper"]),
            "interval_width": mpiw(result["lower"], result["upper"]),
        }
    )
pd.DataFrame(rows).round(2)"""

OUTRO = f"""\
## More

- Source, method and full experiment log: <{REPO}>
- Known limitations: remaining lives above about 125 cycles are underestimated (such predictions
  are flagged `early_life`), and short histories are less accurate.
- Data: NASA Prognostics Center of Excellence, C-MAPSS, CC-BY-4.0. Saxena et al., PHM08, 2008.
- Code: MIT License."""

notebook = nbf.v4.new_notebook()
notebook.metadata.update(
    {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "colab": {"provenance": []},
        "accelerator": "None",
    }
)
notebook.cells = [
    nbf.v4.new_markdown_cell(INTRO),
    nbf.v4.new_code_cell(INSTALL),
    nbf.v4.new_markdown_cell("## Load the models"),
    nbf.v4.new_code_cell(LOAD),
    nbf.v4.new_markdown_cell(
        "## Predict on sample engines\n\n`early_life` marks predictions of 100 or more: the "
        "engine shows little wear yet and may last much longer than predicted."
    ),
    nbf.v4.new_code_cell(PREDICT),
    nbf.v4.new_markdown_cell(
        "## Prediction over an engine's life\n\nAt each cycle the model only sees data up to "
        "that cycle."
    ),
    nbf.v4.new_code_cell(PLOT),
    nbf.v4.new_markdown_cell(UPLOAD_MD),
    nbf.v4.new_code_cell(UPLOAD),
    nbf.v4.new_markdown_cell(REPRODUCE_MD),
    nbf.v4.new_code_cell(REPRODUCE),
    nbf.v4.new_markdown_cell(OUTRO),
]

if "--execute" in sys.argv:
    from nbclient import NotebookClient

    workdir = Path(sys.argv[sys.argv.index("--execute") + 1]) if len(sys.argv) > 2 else ROOT
    NotebookClient(notebook, timeout=900, resources={"metadata": {"path": str(workdir)}}).execute()
nbf.write(notebook, NOTEBOOK)
print(f"wrote {NOTEBOOK.relative_to(ROOT)} (Colab link: {COLAB_URL})")
