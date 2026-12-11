"""
Independent check of decisions.csv (does NOT import policy.py, so it can catch mistakes in it).

    python check_decisions.py                       # uses ../pack/holdout_inputs.csv
    python check_decisions.py path/to/holdout_inputs.csv
"""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
req_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "pack" / "holdout_inputs.csv"
rules = json.load(open(HERE / "DECISION_RULES.json"))
req = pd.read_csv(req_path)
dec = pd.read_csv(HERE / "decisions.csv")
pred = pd.read_csv(HERE / "holdout_predictions.csv")
hist = pd.read_csv(HERE / "customer_history.csv").set_index("customer_id").completed_trips

bad, ok = [], []
def check(name, cond):
    (ok if cond else bad).append(name)

check("columns exactly trip_id,action,p_fail,completed_trips,est_loss,est_benefit",
      list(dec.columns) == ["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"])
check("one row per request, same ids, same order", len(dec) == len(req) and (dec.trip_id.values == req.trip_id.values).all())
check("trip_ids unique", dec.trip_id.is_unique)

A = rules["actions"]; cost = {a: A[a]["cost"] for a in A}; eff = {a: A[a]["effectiveness"] for a in A}
check("only known actions", dec.action.isin(list(A)).all())

n = len(req); cap = math.floor(rules["capacity_share"] * n + 1e-9); bud = rules["budget_per_request"] * n
n_act = int((dec.action != "NO_ACTION").sum()); tot = int(sum(cost[a] for a in dec.action))
check(f"capacity: {n_act} actions <= {cap}", n_act <= cap)
check(f"budget: cost {tot} <= {bud}", tot <= bud)

eta = pd.to_numeric(req.eta_estimate_min, errors="coerce")
check("REASSIGN_DRIVER only where eta known and > 5", not ((dec.action == "REASSIGN_DRIVER").values & ~(eta.notna() & (eta > 5)).values).any())

p = req[["trip_id"]].merge(pred, on="trip_id", how="left").p_fail.to_numpy(float)
check("p_fail equals holdout_predictions.csv", np.allclose(dec.p_fail.to_numpy(float), p, atol=1e-9))

L = rules["loss"]
trips = np.minimum(req.customer_id.map(hist).fillna(0).to_numpy(float), L["trip_cap"])
loss = L["base_loss"] + L["per_completed_trip"] * trips
check("completed_trips from customer_history (unknown = 0, capped)", (dec.completed_trips.to_numpy() == trips).all())
check("est_loss = 50 + 10*min(trips,15)", np.allclose(dec.est_loss.to_numpy(float), loss))
ben = np.array([0.0 if a == "NO_ACTION" else p[i] * eff[a] * loss[i] - cost[a] for i, a in enumerate(dec.action)])
check("est_benefit = p*eff*loss - cost (NO_ACTION = 0)", np.allclose(dec.est_benefit.to_numpy(float), ben, atol=1e-5))
check("every action taken has positive benefit", (ben[dec.action.ne("NO_ACTION").to_numpy()] > 0).all())

print(f"requests {n} | capacity {cap} | budget {bud:g} | actions {n_act} | cost {tot} | est. benefit (simulated) {ben.sum():.2f}")
print("actions:", dec.action.value_counts().to_dict())
for k in ok: print("[OK]  ", k)
for k in bad: print("[FAIL]", k)
sys.exit(1 if bad else 0)