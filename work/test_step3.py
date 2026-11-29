import numpy as np, pandas as pd
import policy

rng = np.random.default_rng(0)
n = 1000
req = pd.DataFrame({
    "trip_id": np.arange(n),
    "customer_id": rng.integers(20001, 21500, n),
    "eta_estimate_min": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(1, 15, n)),
})
p = rng.beta(2, 8, n)                      # fake p_fail, mean about 0.2
hist = pd.read_csv("customer_history.csv").set_index("customer_id").completed_trips
trips, loss = policy.est_loss(req, hist)

for name in ["no_action", "top_risk_contact", "cost_aware"]:
    acts = policy.POLICIES[name](req, p, loss)
    policy.check(req, acts)                 # raises an error if a constraint is broken
    ben = sum(float(policy.eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(acts) if a != "NO_ACTION")
    print(name, "actions:", int((acts != "NO_ACTION").sum()),
          "cost:", sum(policy.COST[a] for a in acts), "est benefit:", round(ben, 1))
print("capacity:", policy.capacity(n), "budget:", policy.budget(n))