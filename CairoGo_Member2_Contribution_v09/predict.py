from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from model_features import REQUEST_COLUMNS, engineer_features, load_lookups


def score_file(input_path: str | Path, output_path: str | Path, repo_dir: str | Path | None = None) -> pd.DataFrame:
    repo = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent
    input_path, output_path = Path(input_path), Path(output_path)

    requests = pd.read_csv(input_path)
    missing = [c for c in REQUEST_COLUMNS if c not in requests.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    customers, drivers, zones, params = load_lookups(repo)
    features = engineer_features(requests, customers, drivers, zones, params)
    model_path = repo / "final_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    model = joblib.load(model_path)

    probabilities = model.predict_proba(features)[:, 1]
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 0.0, 1.0)
    if len(probabilities) != len(requests) or not np.isfinite(probabilities).all():
        raise RuntimeError("Model returned an invalid probability vector")

    output = pd.DataFrame({"trip_id": requests["trip_id"], "p_fail": probabilities})
    output.to_csv(output_path, index=False)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description="Score CairoGo requests with the saved failure-risk model")
    parser.add_argument("--input", required=True, help="CSV containing request-time input columns")
    parser.add_argument("--output", required=True, help="Destination CSV with trip_id,p_fail")
    args = parser.parse_args()
    try:
        scored = score_file(args.input, args.output)
        print(f"Wrote {len(scored)} predictions to {args.output}")
        return 0
    except Exception as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
