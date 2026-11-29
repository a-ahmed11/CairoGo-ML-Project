import pandas as pd, numpy as np
a = pd.read_csv(r"D:\CairoGo_Project\work\decisions_test.csv")
b = pd.read_csv(r"D:\CairoGo_Project\work\decisions_test3.csv")
print("same shape:", a.shape == b.shape, "same columns:", list(a.columns) == list(b.columns))
print("same trip_id order:", (a.trip_id == b.trip_id).all())
diff = a.action != b.action
print("rows with different action:", int(diff.sum()))
for c in ["p_fail", "completed_trips", "est_loss", "est_benefit"]:
    print(c, "max abs diff:", float((a[c] - b[c]).abs().max()))
print(a[diff].head(5).to_string())
print(b[diff].head(5).to_string())