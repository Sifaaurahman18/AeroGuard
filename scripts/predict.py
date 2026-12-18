"""Predict RUL from a C-MAPSS text file or a CSV with named columns.

Example: python scripts/predict.py src/aeroguard/assets/samples/sample_mixed.csv
Each engine is routed automatically to the single- or multi-condition model.
"""

import argparse
from pathlib import Path

from aeroguard.config import DEPLOYED_MODELS_DIR
from aeroguard.inference import DISCLAIMER, AeroGuardService, read_observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="observations file (.txt or .csv)")
    parser.add_argument("--models", type=Path, default=DEPLOYED_MODELS_DIR, help="model directory")
    parser.add_argument("--engines", type=int, nargs="*", help="engine IDs to predict")
    parser.add_argument(
        "--regime", default="auto", choices=["auto", "single_condition", "multi_condition"]
    )
    args = parser.parse_args()

    service = AeroGuardService.from_directory(args.models)
    frame = read_observations(args.input.read_bytes(), args.input.name)
    if args.engines:
        frame = frame[frame["unit_id"].isin(args.engines)]
    print(DISCLAIMER)
    print(service.predict(frame, args.regime).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
