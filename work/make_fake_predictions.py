import numpy as np, pandas as pd
req = pd.read_csv(r"D:\CairoGo_Project\pack\holdout_inputs.csv")
rng = np.random.default_rng(0)
pd.DataFrame({"trip_id": req.trip_id, "p_fail": rng.beta(2, 8, len(req))}) \
  .to_csv(r"D:\CairoGo_Project\work\fake_predictions.csv", index=False)
print("rows:", len(req))