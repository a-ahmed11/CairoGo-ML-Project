"""
task3_compare.py
Task 3 (model comparison) and Task 3b (holdout ranking check).

* One chronological split: earlier 80% of trips.csv = train, later 20% = validation.
* The same split and the same features (model_features.py) for every model.
* Writes results_task3.json (keys named as in RESULTS_SCHEMA.md). Missing or incomplete lookup
  CSVs are rebuilt from the pack; nothing else is modified.
Run from inside the team folder:  python task3_compare.py
"""

import json
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

import final_model
import model_features as mf
from cairogo_task4_task5 import local_consensus_predictions

warnings.filterwarnings("ignore")

TEAM_DIR = Path(__file__).resolve().parent
PACK_DIR = TEAM_DIR.parent / "pack"
FIXED_K = 25
THRESHOLD = 0.2          # same threshold as the Local-k cost in the assignment
TOP_SHARE = 0.15


def ensure_lookups():
    """Make sure the lookup files that model_features.py needs exist AND have the right columns.
    (An old driver_lookup.csv had only driver_id and rating_avg, which is not enough.)"""
    required = {
        "customer_lookup.csv": ["customer_id", "signup_date", "channel", "home_zone", "loyalty_tier"],
        "zone_lookup.csv": ["zone_name", "legacy_name", "zone_type", "has_metro"],
        "driver_lookup.csv": ["driver_id", "join_date", "vehicle_type", "experience_months",
                              "home_zone", "rating_avg"],
    }
    broken = []
    for name, columns in required.items():
        path = TEAM_DIR / name
        if not path.exists() or not set(columns).issubset(pd.read_csv(path, nrows=1).columns):
            broken.append(name)
    if not (TEAM_DIR / "prep_params.json").exists():
        broken.append("prep_params.json")
    if not broken:
        return
    with tempfile.TemporaryDirectory() as tmp:
        mf.build_lookup_tables(PACK_DIR, tmp)
        for name in broken:
            shutil.copy(Path(tmp) / name, TEAM_DIR / name)
    print("rebuilt lookup files:", broken)


def recall_at_top(y, p, share=TOP_SHARE):
    """Share of all real failures that sit inside the highest-risk 15% of requests."""
    k = int(share * len(y))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def cost_at_threshold(y, p, threshold=THRESHOLD):
    """(4*FN + FP) / n when every request with p >= threshold is flagged."""
    flagged = p >= threshold
    fn = int(((~flagged) & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    return (4 * fn + fp) / len(y)


def cost_top15_total(y, p, share=TOP_SHARE):
    """4*FN + FP (a count) when exactly the top 15% are flagged: the capacity-limited view."""
    k = int(share * len(y))
    flagged = np.zeros(len(y), dtype=bool)
    flagged[np.argsort(-p, kind="stable")[:k]] = True
    fn = int(((~flagged) & (y == 1)).sum())
    fp = int((flagged & (y == 0)).sum())
    return 4 * fn + fp


def evaluate(y, p):
    return {
        "auc": round(float(roc_auc_score(y, p)), 6),
        "recall_at_15": round(recall_at_top(y, p), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "cost": round(cost_at_threshold(y, p), 6),
        "cost_top15_total": cost_top15_total(y, p),
    }


def run_comparison():
    ensure_lookups()
    customers, drivers, zones, params = mf.load_lookups(TEAM_DIR)

    trips = pd.read_csv(PACK_DIR / "trips.csv").sort_values("request_ts").reset_index(drop=True)
    cut = int(0.8 * len(trips))
    train, valid = trips.iloc[:cut], trips.iloc[cut:]
    X_train = mf.engineer_features(train, customers, drivers, zones, params)
    X_valid = mf.engineer_features(valid, customers, drivers, zones, params)
    y_train, y_valid = train["request_failed"].values, valid["request_failed"].values

    split_info = {
        "train_rows": len(train), "valid_rows": len(valid),
        "train_end": str(train["request_ts"].iloc[-1]), "valid_start": str(valid["request_ts"].iloc[0]),
    }

    scores = {}
    for name, pipe in mf.make_model_pipelines(FIXED_K).items():
        pipe.fit(X_train, y_train)
        scores[name] = evaluate(y_valid, pipe.predict_proba(X_valid)[:, 1])
        print(f"{name:13s}", scores[name])

    # Local-k (Task 5 idea) on the SAME split: scaled features fitted on the training part only.
    prep = mf.make_model_pipelines(FIXED_K)["knn_scaled"].named_steps["prep"]
    a_train = np.asarray(prep.fit_transform(X_train), dtype=np.float32)
    a_valid = np.asarray(prep.transform(X_valid), dtype=np.float32)
    p_local, _, _ = local_consensus_predictions(a_train, y_train, a_valid)
    scores["local_k"] = evaluate(y_valid, p_local)
    print(f"{'local_k':13s}", scores["local_k"])
    return scores, split_info


def build_results(scores):
    best_other = max(["logistic", "hgb", "knn_scaled"], key=lambda m: scores[m]["auc"])
    nn = scores["nn_scaled"]
    clearly_better = (nn["auc"] >= scores[best_other]["auc"] + 0.01
                      and nn["recall_at_15"] >= scores[best_other]["recall_at_15"] + 0.01)

    def keep(m):
        return {k: scores[m][k] for k in ["auc", "recall_at_15", "brier", "cost"]}

    return {
        "validation": {
            "logistic": keep("logistic"),
            "hgb": keep("hgb"),
            "knn_fixed": {"k": FIXED_K, **keep("knn_scaled")},
            "local_k": keep("local_k"),
            "nn": {"auc": nn["auc"], "recall_at_15": nn["recall_at_15"],
                   "hidden_layers": [64, 32], "early_stopping": True},
        },
        "knn_scaling": "scaled" if scores["knn_scaled"]["auc"] >= scores["knn_unscaled"]["auc"] else "unscaled",
        "nn_scaling": {"auc_scaled": scores["nn_scaled"]["auc"], "auc_unscaled": scores["nn_unscaled"]["auc"]},
        "nn_decision": "deploy" if clearly_better else "do_not_deploy",
        "self_reported_holdout_recall": scores["hgb"]["recall_at_15"],
    }


def check_holdout_file():
    """Task 3b: the saved ranking must cover every holdout row and match the final model."""
    customers, drivers, zones, params = mf.load_lookups(TEAM_DIR)
    holdout = pd.read_csv(PACK_DIR / "holdout_inputs.csv")
    saved = pd.read_csv(TEAM_DIR / "holdout_predictions.csv")

    checks = {
        "columns are trip_id,p_fail": list(saved.columns) == ["trip_id", "p_fail"],
        "same trip_ids as holdout_inputs.csv": set(saved["trip_id"]) == set(holdout["trip_id"]),
        "one row per trip_id": bool(saved["trip_id"].is_unique),
        "no missing p_fail": int(saved["p_fail"].isna().sum()) == 0,
        "all p_fail in [0, 1]": bool(saved["p_fail"].between(0, 1).all()),
    }
    features = mf.engineer_features(holdout, customers, drivers, zones, params)
    fresh = final_model.load_model().predict_proba(features)[:, 1]
    merged = holdout[["trip_id"]].assign(fresh=fresh).merge(saved, on="trip_id")
    max_diff = float((merged["fresh"] - merged["p_fail"]).abs().max())
    checks["saved file equals a fresh run of final_model.py (max diff < 1e-6)"] = max_diff < 1e-6

    for text, ok in checks.items():
        print(("[OK]   " if ok else "[FAIL] ") + text)
    print("max abs difference vs fresh run:", max_diff)
    print("mean predicted failure probability:", round(float(saved["p_fail"].mean()), 4))
    return checks


if __name__ == "__main__":
    scores, split_info = run_comparison()
    results = build_results(scores)
    (TEAM_DIR / "results_task3.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nsplit:", split_info)
    print(json.dumps(results, indent=2))
    print("\n--- Task 3b: holdout_predictions.csv ---")
    check_holdout_file()