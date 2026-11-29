import json, math
import numpy as np, pandas as pd
req = pd.read_csv(r"D:\CairoGo_Project\pack\holdout_inputs.csv")
d = pd.read_csv(r"D:\CairoGo_Project\work\decisions_test.csv")
s = json.load(open(r"D:\CairoGo_Project\work\summary_test.json"))
n = len(req)
print("columns ok:", list(d.columns) == ["trip_id","action","p_fail","completed_trips","est_loss","est_benefit"])
print("one row per request, same order:", len(d) == n and (d.trip_id.values == req.trip_id.values).all())
print("n:", n, "capacity:", math.floor(0.15*n), "actions:", int((d.action != "NO_ACTION").sum()))
cost = {"NO_ACTION":0,"CONTACT_CUSTOMER":5,"REASSIGN_DRIVER":15,"OFFER_INCENTIVE":30}
print("total cost:", int(d.action.map(cost).sum()), "budget:", 3*n)
eta = pd.to_numeric(req.eta_estimate_min, errors="coerce")
bad = ((d.action == "REASSIGN_DRIVER") & ~(eta > 5)).sum()
print("REASSIGN on ineligible:", int(bad))
print("est_loss range:", d.est_loss.min(), d.est_loss.max())
print(d.action.value_counts().to_dict())
print("summary matches:", s["n_actions"] == int((d.action != "NO_ACTION").sum()),
      abs(s["est_benefit_total"] - d.est_benefit.sum()) < 0.01)