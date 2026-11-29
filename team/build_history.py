"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
import sys, os , pandas as pd
pack = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
# TODO: read trips.csv and recent_labelled.csv, keep request_failed == 0, count per customer_id, save customer_history.csv next to policy.py
cols = ["customer_id", "request_failed"]
trips = pd.read_csv(os.path.join(pack, "trips.csv"), usecols=cols)
recent = pd.read_csv(os.path.join(pack, "recent_labelled.csv"), usecols=cols)

both = pd.concat([trips, recent], ignore_index=True)
done = both[both["request_failed"] == 0]
hist = done.groupby("customer_id").size().rename("completed_trips").reset_index()

hist.to_csv(os.path.join(here, "customer_history.csv"), index=False)

print("wrote customer_history.csv")
