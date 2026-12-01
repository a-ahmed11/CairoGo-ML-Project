from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, brier_score_loss

from model_features import (
    build_lookup_tables, engineer_features, make_model_pipelines, load_lookups
)


def recall_at_15(y_true, p_fail: np.ndarray, trip_ids: pd.Series) -> tuple[float, dict]:
    """Recall among the top floor(15% * N), ties resolved by trip_id ascending."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_fail, dtype=float)
    ids = np.asarray(trip_ids)
    n = len(y)
    k = int(np.floor(0.15 * n))
    order = np.lexsort((ids, -p))
    selected = order[:k]
    positives = int(y.sum())
    tp = int(y[selected].sum())
    fp = int(k - tp)
    fn = int(positives - tp)
    recall = float(tp / positives) if positives else float("nan")
    # policy_notes.md: one missed failure costs about 4x an unnecessary review.
    # This is a relative ranking-cost unit, not EGP or realised profit.
    relative_cost = float(4 * fn + fp)
    return recall, {"n": n, "k": k, "tp": tp, "fp": fp, "fn": fn, "relative_cost_4x_miss": relative_cost}


def evaluate(y_true: pd.Series, probabilities: np.ndarray, trip_ids: pd.Series) -> dict:
    auc = float(roc_auc_score(y_true, probabilities)) if pd.Series(y_true).nunique() == 2 else float("nan")
    recall, detail = recall_at_15(y_true, probabilities, trip_ids)
    brier = float(brier_score_loss(y_true, probabilities))
    return {
        "auc": round(auc, 6),
        "recall_at_15": round(recall, 6),
        "brier": round(brier, 6),
        "cost": round(detail["relative_cost_4x_miss"], 3),
        "ranking_detail": detail,
    }


def _json_clean(obj):
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def run(pack_dir: str | Path, output_dir: str | Path, val_fraction: float = 0.20, k: int = 25) -> dict:
    started = time.time()
    pack_dir, output_dir = Path(pack_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        "trips.csv", "recent_labelled.csv", "holdout_inputs.csv",
        "customers.csv", "drivers.csv", "zones.csv", "PACK_VERSION.json",
    ]
    missing_files = [name for name in required_files if not (pack_dir / name).exists()]
    if missing_files:
        raise FileNotFoundError(f"Pack folder is missing required files: {missing_files}")

    # The compact lookup tables and preprocessing configuration are created from allowed
    # static metadata tables. They are the only data-derived CSVs saved beside predict.py.
    build_lookup_tables(pack_dir, output_dir)
    customers, drivers, zones, params = load_lookups(output_dir)

    trips = pd.read_csv(pack_dir / "trips.csv", parse_dates=["request_ts"])
    if "request_failed" not in trips.columns:
        raise ValueError("trips.csv must contain request_failed")
    trips = trips.sort_values(["request_ts", "trip_id"], kind="mergesort").reset_index(drop=True)

    n = len(trips)
    split_at = int(np.floor((1.0 - val_fraction) * n))
    if split_at <= 0 or split_at >= n:
        raise ValueError("val_fraction leaves an empty training or validation period")
    train_df = trips.iloc[:split_at].copy()
    val_df = trips.iloc[split_at:].copy()
    boundary = pd.Timestamp(val_df["request_ts"].min()).isoformat()

    X_train = engineer_features(train_df, customers, drivers, zones, params)
    X_val = engineer_features(val_df, customers, drivers, zones, params)
    y_train = train_df["request_failed"].astype(int)
    y_val = val_df["request_failed"].astype(int)
    

    model_pipelines = make_model_pipelines(k=k)
    fit_metrics = {}
    predictions = {}
    fitted = {}
    eval_order = ["logistic", "hgb", "knn_scaled", "knn_unscaled", "nn_scaled", "nn_unscaled"]
    for name in eval_order:
        model = model_pipelines[name]
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_val)[:, 1]
        predictions[name] = np.asarray(probs, dtype=float)
        fitted[name] = model
        fit_metrics[name] = evaluate(y_val, predictions[name], val_df["trip_id"])
        if name.startswith("nn_"):
            estimator = model.named_steps["model"]
            fit_metrics[name]["n_iter"] = int(estimator.n_iter_)
            fit_metrics[name]["hidden_layers"] = [64, 32]
            fit_metrics[name]["early_stopping"] = True

    # Required kNN and NN variants are compared on the exact same chronological validation slice.
    chosen_knn = "knn_scaled"  # course contract explicitly expects the selected kNN to use scaling
    chosen_nn = max(
        ["nn_scaled", "nn_unscaled"],
        key=lambda name: (fit_metrics[name]["recall_at_15"], fit_metrics[name]["auc"], -fit_metrics[name]["brier"]),
    )

    conventional = ["logistic", "hgb", chosen_knn]
    best_conventional = max(
        conventional,
        key=lambda name: (fit_metrics[name]["recall_at_15"], fit_metrics[name]["auc"], -fit_metrics[name]["brier"]),
    )
    nn_clearly_better = (
        fit_metrics[chosen_nn]["auc"] >= fit_metrics[best_conventional]["auc"] + 0.01
        and fit_metrics[chosen_nn]["recall_at_15"] >= fit_metrics[best_conventional]["recall_at_15"]
    )
    final_model_name = chosen_nn if nn_clearly_better else best_conventional
    nn_decision = "deploy" if nn_clearly_better else "do_not_deploy"

    # Train the selected architecture on all public labelled periods. Recent labels are
    # included only after the audited distance-unit repair; holdout labels are never read.
    recent = pd.read_csv(pack_dir / "recent_labelled.csv", parse_dates=["request_ts"])
    full_labeled = pd.concat([trips, recent], ignore_index=True)
    full_labeled = full_labeled.sort_values(["request_ts", "trip_id"], kind="mergesort").reset_index(drop=True)
    X_full = engineer_features(full_labeled, customers, drivers, zones, params)
    y_full = full_labeled["request_failed"].astype(int)
    final_model = make_model_pipelines(k=k)[final_model_name]
    final_model.fit(X_full, y_full)
    joblib.dump(final_model, output_dir / "final_model.joblib", compress=3)

    # Score each holdout row once, in its original order; holdout labels are not available.
    holdout = pd.read_csv(pack_dir / "holdout_inputs.csv", parse_dates=["request_ts"])
    X_holdout = engineer_features(holdout, customers, drivers, zones, params)
    holdout_prob = np.clip(final_model.predict_proba(X_holdout)[:, 1], 0.0, 1.0)
    holdout_predictions = pd.DataFrame({"trip_id": holdout["trip_id"], "p_fail": holdout_prob})
    holdout_predictions.to_csv(output_dir / "holdout_predictions.csv", index=False, float_format="%.10f")

    # Validation metrics used for self-reported holdout recall are from labelled validation data,
    # never from the holdout, whose outcomes are hidden.
    final_validation_prob = predictions[final_model_name]
    chosen_validation = fit_metrics[final_model_name]

    # Schema-ready patch for Member 2 only; other team tasks are intentionally not filled here.
    member2_results = {
        "self_reported_holdout_recall": chosen_validation["recall_at_15"],
        "validation": {
            "logistic": {k2: fit_metrics["logistic"][k2] for k2 in ("auc", "recall_at_15", "brier", "cost")},
            "hgb": {k2: fit_metrics["hgb"][k2] for k2 in ("auc", "recall_at_15", "brier", "cost")},
            "knn_fixed": {
                "k": int(k),
                **{k2: fit_metrics[chosen_knn][k2] for k2 in ("auc", "recall_at_15", "brier", "cost")},
            },
            "nn": {
                "auc": fit_metrics[chosen_nn]["auc"],
                "recall_at_15": fit_metrics[chosen_nn]["recall_at_15"],
                "hidden_layers": [64, 32],
                "early_stopping": True,
            },
        },
        "knn_scaling": "scaled",
        "nn_scaling": {
            "auc_scaled": fit_metrics["nn_scaled"]["auc"],
            "auc_unscaled": fit_metrics["nn_unscaled"]["auc"],
        },
        "nn_decision": nn_decision,
    }
    member2_results = _json_clean(member2_results)
    (output_dir / "results_member2.json").write_text(json.dumps(member2_results, indent=2), encoding="utf-8")

    comparison_rows = []
    for name in eval_order:
        row = {"model": name, **{key: value for key, value in fit_metrics[name].items() if key != "ranking_detail"}}
        row.update({f"top15_{key}": value for key, value in fit_metrics[name]["ranking_detail"].items()})
        comparison_rows.append(row)
    pd.DataFrame(comparison_rows).to_csv(output_dir / "model_comparison.csv", index=False)

    version = json.loads((pack_dir / "PACK_VERSION.json").read_text(encoding="utf-8"))
    metadata = {
        "pack_version": int(version["version"]),
        "final_model": final_model_name,
        "final_model_type": type(final_model.named_steps["model"]).__name__,
        "final_training_rows": int(len(full_labeled)),
        "historical_training_rows_for_comparison": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "time_split_fraction": float(1.0 - val_fraction),
        "validation_boundary_inclusive": boundary,
        "k": int(k),
        "features": [
            "request-time trip features", "customer static attributes and tenure at request",
            "driver static attributes and tenure at request", "pickup/dropoff zone descriptors",
        ],
        "excluded": [
            "trip_id as predictor", "raw customer_id and driver_id as numeric predictors",
            "request_failed from predictor inputs", "actual_trip_time_min", "cancel_reason",
            "trip_rating", "support_ticket_flag",
        ],
        "recent_labelled_used_for_final_fit": True,
        "holdout_labels_used": False,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "elapsed_seconds": round(time.time() - started, 2),
        "metrics": fit_metrics,
        "selected_model": final_model_name,
        "selection_rule": "highest Recall@15, then AUC, then lowest Brier among conventional models; NN only if AUC >= best conventional + 0.01 and Recall@15 is not lower",
        "validation_cost_definition": "4 * missed failures + unnecessary top-15% reviews; relative cost units from policy_notes.md (a missed failure costs about 4x an unnecessary review), not EGP",
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(_json_clean(metadata), indent=2), encoding="utf-8")

    # Verify the CLI predictor reproduces the training-time holdout scoring.
    from predict import score_file
    temp_input = output_dir / "_holdout_for_repro_test.csv"
    temp_output = output_dir / "_holdout_repro_test.csv"
    holdout.to_csv(temp_input, index=False)
    rerun = score_file(temp_input, temp_output, repo_dir=output_dir)
    max_abs_diff = float(np.max(np.abs(rerun["p_fail"].to_numpy() - holdout_predictions["p_fail"].to_numpy())))
    temp_input.unlink(missing_ok=True)
    temp_output.unlink(missing_ok=True)
    if max_abs_diff > 1e-10:
        raise RuntimeError(f"Saved predictor did not reproduce holdout predictions (max diff {max_abs_diff})")
    metadata["predict_reproduction_max_abs_diff"] = max_abs_diff
    (output_dir / "model_metadata.json").write_text(json.dumps(_json_clean(metadata), indent=2), encoding="utf-8")

    summary = {
        "pack_version": int(version["version"]),
        "final_model": final_model_name,
        "nn_decision": nn_decision,
        "validation_boundary": boundary,
        "validation_rows": len(val_df),
        "holdout_rows": len(holdout),
        "self_reported_holdout_recall": chosen_validation["recall_at_15"],
        "holdout_probability_min": float(holdout_prob.min()),
        "holdout_probability_max": float(holdout_prob.max()),
        "holdout_probability_mean": float(holdout_prob.mean()),
        "predict_reproduction_max_abs_diff": max_abs_diff,
    }
    (output_dir / "member2_summary.json").write_text(json.dumps(_json_clean(summary), indent=2), encoding="utf-8")
    return {"results": member2_results, "summary": summary, "metrics": fit_metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and validate CairoGo Member 2 models")
    parser.add_argument("--pack", required=True, help="Path to the assigned CairoGo pack folder")
    parser.add_argument("--output-dir", default=".", help="Folder for model, lookups and outputs")
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--k", type=int, default=25)
    args = parser.parse_args()
    try:
        result = run(args.pack, args.output_dir, args.val_fraction, args.k)
        print(json.dumps(result["summary"], indent=2))
        print("\nModel comparison:")
        print(pd.read_csv(Path(args.output_dir) / "model_comparison.csv").to_string(index=False))
        return 0
    except Exception as exc:
        print(f"Training failed: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
