"""
CairoGo predict.py  (Step 1 fix)
================================
Usage:
    python predict.py --input in.csv --output out.csv

Why this version: the model was trained with model_features.engineer_features()
(zone-name fix, miles->km fix, customer/driver/zone joins, time features).
predict.py now calls that SAME function, so training and prediction can never
drift apart again. It reads only small lookup files that sit next to it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import model_features as mf
from final_model import load_model

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="CairoGo failure-probability predictor")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args()

    raw = pd.read_csv(args.input)

    # Lookup tables + repair parameters live next to this script (allowed by the contract).
    customers, drivers, zones, params = mf.load_lookups(HERE)

    # Same feature pipeline as training: zone fix, unit fix, joins, time features.
    features = mf.engineer_features(raw, customers, drivers, zones, params)

    p_fail = load_model().predict_proba(features)[:, 1]

    out = pd.DataFrame({"trip_id": raw["trip_id"].to_numpy(), "p_fail": p_fail})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {len(out)} predictions to {args.output}")


if __name__ == "__main__":
    main()