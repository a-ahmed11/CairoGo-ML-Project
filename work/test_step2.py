import pandas as pd
import policy

hist = pd.read_csv("customer_history.csv").set_index("customer_id").completed_trips

# Test 1: quiz example (p=0.4, 20 trips -> capped at 15, loss=200)
h = pd.Series({999: 20})
trips, loss = policy.est_loss(pd.DataFrame({"customer_id": [999]}), h)
print("trips, loss:", trips, loss)                      # expect [15.] [200.]
for a in ["CONTACT_CUSTOMER", "REASSIGN_DRIVER", "OFFER_INCENTIVE"]:
    print(a, policy.eib([0.4], loss, a))                # expect 7, 13, 14

# Test 2: unknown customer
print("unknown:", policy.est_loss(pd.DataFrame({"customer_id": [-1]}), hist))   # expect 0 trips, loss 50

# Test 3: real customers
print("real:", policy.est_loss(pd.DataFrame({"customer_id": [20001, 20002, 20003]}), hist))  # loss 80, 70, 180