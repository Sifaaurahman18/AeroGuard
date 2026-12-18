"""Mirror every result CSV into the local MLflow store (sqlite:///mlflow.db)."""

import mlflow
import pandas as pd

from aeroguard.config import RESULTS_DIR, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
for path in sorted(RESULTS_DIR.glob("*.csv")):
    table = pd.read_csv(path)
    mlflow.set_experiment(path.stem)
    for i, row in table.iterrows():
        with mlflow.start_run(run_name=str(row.get("run", i))):
            for key, value in row.dropna().items():
                if isinstance(value, float):
                    mlflow.log_metric(key, value)
                else:
                    mlflow.log_param(key, value)
    print(f"logged {len(table)} runs from {path.name}")
