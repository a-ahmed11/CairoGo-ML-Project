import numpy as np, pandas as pd
import policy

hist = pd.read_csv("customer_history.csv").set_index("customer_id").completed_trips

def run(label, a, b, seed):
    rng = np.random.default_rng(seed)
    n = 1000
    req = pd.DataFrame({
        "trip_id": np.arange(n),
        "customer_id": rng.integers(20001, 21500, n),
        "eta_estimate_min": np.where(rng.random(n) < 0.1, np.nan, rng.uniform(1, 15, n)),
    })
    p = rng.beta(a, b, n)
    trips, loss = policy.est_loss(req, hist)
    print("==", label, "mean p =", round(p.mean(), 3))
    for name in ["top_risk_contact", "cost_aware", "proposed"]:
        acts = policy.POLICIES[name](req, p, loss)
        policy.check(req, acts)
        ben = policy._total_eib(p, loss, acts)
        print(f"{name:17s} actions={int((acts != 'NO_ACTION').sum()):4d} "
              f"cost={sum(policy.COST[x] for x in acts):5d} est_benefit={ben:8.1f}")
    a1 = policy.proposed(req, p, loss); a2 = policy.proposed(req, p, loss)
    print("deterministic:", bool((a1 == a2).all()))

run("normal", 2, 8, 0)
run("high risk", 6, 3, 1)