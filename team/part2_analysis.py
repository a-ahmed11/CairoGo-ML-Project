"""
Part 2 analysis -> results_decision.json   (the `decision` block of results.json)

Run from the team folder (needs policy.py, DECISION_RULES.json, customer_history.csv, segments.csv,
holdout_predictions.csv, model_features.py and the pack folder next to the team folder):

    python part2_analysis.py

Honesty notes
  * Every money figure is an ESTIMATE under published assumptions (simulated), never profit.
  * "simulated benefit" on validation data = sum over actioned requests of
        true_failure * effectiveness * est_loss - cost        (uses the TRUE labels)
  * Validation never touches the holdout. The model used here is trained on trips.csv only.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

import model_features as mf
import policy as pl

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
PACK = HERE.parent / "pack"
SEED, N_BOOT = 42, 200
TOP = 0.15


def recall_top(y, p, share=TOP):
    k = int(share * len(y))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def sim_per_request(actions, y, loss):
    """Simulated benefit of each request's action using the TRUE label y."""
    out = np.zeros(len(actions))
    for i, a in enumerate(actions):
        if a != "NO_ACTION":
            out[i] = y[i] * pl.EFF[a] * loss[i] - pl.COST[a]
    return out


def main() -> None:
    customers, drivers, zones, params = mf.load_lookups(HERE)
    trips = pd.read_csv(PACK / "trips.csv", parse_dates=["request_ts"]).sort_values("request_ts").reset_index(drop=True)
    recent = pd.read_csv(PACK / "recent_labelled.csv")
    hold = pd.read_csv(PACK / "holdout_inputs.csv")
    seg = pd.read_csv(HERE / "segments.csv").set_index("customer_id").cluster
    hist_full = pd.read_csv(HERE / "customer_history.csv").set_index("customer_id").completed_trips
    hold_pred = pd.read_csv(HERE / "holdout_predictions.csv")

    # =============================== A. public holdout ===============================================
    p_h = hold[["trip_id"]].merge(hold_pred, on="trip_id", how="left").p_fail.to_numpy(float)
    trips_h, loss_h = pl.est_loss(hold, hist_full)
    acts = {n: f(hold, p_h, loss_h) for n, f in pl.POLICIES.items()}
    for a in acts.values():
        pl.check(hold, a)
    est = {n: round(pl._total_eib(p_h, loss_h, a), 2) for n, a in acts.items()}
    prop = acts["proposed"]
    public = {
        "n_requests": int(len(hold)), "capacity": int(pl.capacity(len(hold))), "budget": float(pl.budget(len(hold))),
        "n_actions": int((prop != "NO_ACTION").sum()), "total_cost": float(sum(pl.COST[a] for a in prop)),
        "est_benefit": {"no_action": 0, "top_risk_contact": est["top_risk_contact"],
                        "cost_aware": est["cost_aware"], "proposed": est["proposed"]},
    }
    print("A. holdout estimated benefit (simulated, EGP):", public["est_benefit"])

    # ===================== validation set-up (trips-only model, history known before) ================
    X_all = mf.engineer_features(trips, customers, drivers, zones, params)
    y_all = trips["request_failed"].to_numpy()
    cut = int(0.8 * len(trips))                               # same chronological 80/20 as Task 3
    model_a = mf.make_model_pipelines()["hgb"].fit(X_all.iloc[:cut], y_all[:cut])
    X_val, y_val = X_all.iloc[cut:].reset_index(drop=True), y_all[cut:]
    p_val = model_a.predict_proba(X_val)[:, 1]

    model_full = mf.make_model_pipelines()["hgb"].fit(X_all, y_all)
    X_rec = mf.engineer_features(recent, customers, drivers, zones, params)
    p_rec = model_full.predict_proba(X_rec)[:, 1]
    y_rec = recent["request_failed"].to_numpy()
    hist_trips = trips[trips.request_failed == 0].groupby("customer_id").size()   # known BEFORE recent
    _, loss_rec = pl.est_loss(recent, hist_trips)

    # ======================= B. do segments help the decisions? ======================================
    # "with segments": per-segment recalibration of p_fail (observed/predicted failure rate), learned on the
    # later 20% of trips (model_a), then the same policy runs on the corrected probabilities.
    val_seg = trips.iloc[cut:]["customer_id"].map(seg).fillna(-1).astype(int).to_numpy()
    factor = {}
    for s in sorted(set(val_seg)):
        m = val_seg == s
        factor[s] = float(np.clip(y_val[m].mean() / max(p_val[m].mean(), 1e-6), 0.5, 2.0)) if m.sum() >= 50 else 1.0
    rec_seg = recent["customer_id"].map(seg).fillna(-1).astype(int).to_numpy()
    p_rec_seg = np.clip(p_rec * np.array([factor.get(s, 1.0) for s in rec_seg]), 0, 1)

    a_without = pl.proposed(recent, p_rec, loss_rec)
    a_with = pl.proposed(recent, p_rec_seg, loss_rec)
    for a in (a_without, a_with):
        pl.check(recent, a)
    b_without, b_with = sim_per_request(a_without, y_rec, loss_rec), sim_per_request(a_with, y_rec, loss_rec)
    diff_i = b_with - b_without
    rng = np.random.default_rng(SEED)
    boots = np.array([diff_i[rng.integers(0, len(diff_i), len(diff_i))].sum() for _ in range(1000)])
    diff, diff_std = float(diff_i.sum()), float(boots.std(ddof=1))
    claim = "helps" if diff > 2 * diff_std else "hurts" if diff < -2 * diff_std else "no_difference"
    print(f"B. simulated benefit without segments {b_without.sum():.1f} | with {b_with.sum():.1f} | diff {diff:+.1f} "
          f"(std {diff_std:.1f}) -> {claim}; factors {({k: round(v, 3) for k, v in factor.items()})}")

    # segment table on the public holdout (cluster -1 = customer not in segments.csv)
    hold_seg = hold["customer_id"].map(seg).fillna(-1).astype(int).to_numpy()
    table = []
    for s in sorted(set(hold_seg)):
        m = hold_seg == s
        table.append({"cluster": int(s), "n_requests": int(m.sum()), "mean_est_loss": round(float(loss_h[m].mean()), 2),
                      "share_actioned": round(float((prop[m] != "NO_ACTION").mean()), 4)})
    est_rec_opt = pl._total_eib(p_rec, loss_rec, a_without)
    explanation = (
        f"On recent_labelled (model and customer history built from trips only) the policy without segments earns a "
        f"simulated {b_without.sum():.0f} EGP and the version that rescales p_fail per segment earns {b_with.sum():.0f} EGP, a difference of "
        f"{diff:+.0f} (bootstrap std {diff_std:.0f}), which is {'larger' if claim != 'no_difference' else 'not larger'} than 2 std, so the claim is "
        f"'{claim}'. Cluster numbers are arbitrary labels and the two segments differ little once the model already sees "
        f"customer features. The policy's own estimate on this batch is {est_rec_opt:.0f} EGP versus {b_without.sum():.0f} simulated "
        f"with true labels: picking the highest estimates also picks the most optimistic predictions.")
    segments_analysis = {
        "validation": "model + customer history from trips.csv only; decisions evaluated on recent_labelled with its true labels",
        "policy_without_segments_sim": round(float(b_without.sum()), 2),
        "policy_with_segments_sim": round(float(b_with.sum()), 2),
        "difference": round(diff, 2), "difference_std": round(diff_std, 2), "claim": claim,
        "explanation": explanation, "segment_table": table,
    }

    # ================================ C. calibration (isotonic) ======================================
    half = len(p_val) // 2
    iso = IsotonicRegression(out_of_bounds="clip").fit(p_val[:half], y_val[:half])
    b_before = brier_score_loss(y_val[half:], p_val[half:])
    b_after = brier_score_loss(y_val[half:], iso.predict(p_val[half:]))
    calibration = {"method": "isotonic regression",
                   "split": "model trained on first 80% of trips (time order); isotonic fitted on the first half of the later 20%, Brier measured on its second half",
                   "brier_before": round(float(b_before), 6), "brier_after": round(float(b_after), 6)}
    print(f"C. Brier before {b_before:.5f} after isotonic {b_after:.5f}")

    # ================================ D. uncertainty (bootstrap) =====================================
    point = recall_top(y_val, p_val)
    rng = np.random.default_rng(SEED)
    rs = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y_val), len(y_val))
        rs.append(recall_top(y_val[idx], p_val[idx]))
    lo, hi = np.percentile(rs, [2.5, 97.5])
    uncertainty = {"metric": "recall_at_15", "point": round(point, 6), "ci_low": round(float(lo), 6),
                   "ci_high": round(float(hi), 6), "method": "bootstrap over validation requests (95% percentile interval)",
                   "n_resamples": N_BOOT}
    print(f"D. recall@15 {point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    # ================================ E. error by group ==============================================
    k = int(TOP * len(y_val))
    in_top = np.zeros(len(y_val), bool)
    in_top[np.argsort(-p_val, kind="stable")[:k]] = True
    ztype = X_val["pickup_zone_type"].astype(str).to_numpy()
    miss = {}
    for t in sorted(set(ztype)):
        m = (ztype == t) & (y_val == 1)
        miss[t] = round(float((~in_top[m]).mean()), 4) if m.sum() else 0.0
    worst = max(miss, key=miss.get)
    print("E. missed-failure share by pickup zone type:", miss, "worst:", worst)

    decision = {"rules_version": "V4",
                "policy_name": "cost-penalised greedy: best eligible action by benefit minus lambda*cost, lambda chosen per batch",
                "public_holdout": public, "segments_analysis": segments_analysis, "calibration": calibration,
                "uncertainty": uncertainty, "error_by_group": {"group": "pickup_zone_type", "miss_rate": miss, "worst_group": worst}}
    (HERE / "results_decision.json").write_text(json.dumps({"decision": decision}, indent=2), encoding="utf-8")
    print("\nWrote results_decision.json")


if __name__ == "__main__":
    main()