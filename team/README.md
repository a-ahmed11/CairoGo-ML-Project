# CairoGo – Team submission (Parts 1–3)

**Repository (private):** https://github.com/a-ahmed11/CairoGo-ML-Project

**Team:** see `team.csv` (leader first). **Data pack:** version 9.

## Who did what

| Member (ID) | Tasks |
|---|---|
| 20240009 | part 2 & 3 |
| 20220943 | part 1 - task 1 & 2 |
| 20240489 | part 1 - task 3 & 3b |
| 20230768 | part 1 - task 4 & 5 |
| 20240607 | part 1 - task 6 & 7 & 8 |

## Final model
- **Model:** HistGradientBoostingClassifier (220 trees), exported as plain Python/numpy code in `final_model.py`
  (no pickle, so it runs on any scikit-learn version). Validation (time-based 80/20 split on `trips.csv`):
  AUC 0.923, recall in the top 15% 0.661 – better than logistic, kNN, Local-k and the neural network.
- **Trained on:** `trips.csv` + `recent_labelled.csv` after the repairs below.
- **Neural network:** not deployed (clearly worse than the tree model).

## Data repairs (applied identically in training and in `predict.py`, through `model_features.py`)
1. **Zone names:** legacy names (Badr City, Helwan, Madinaty) are mapped to the current `zone_name`.
2. **Unit shift:** `distance_km` switched to miles on 2026-08-30; it is multiplied by 1.609344 from that day
   (requests with an unreadable timestamp are treated as after the shift).
3. **Leakage:** `actual_trip_time_min`, `cancel_reason`, `trip_rating`, `support_ticket_flag` are never used.
4. Missing values, new customers and new drivers are handled inside the pipeline.

## Policy (Part 2)
For every request the policy computes the estimated benefit of each eligible action as p_fail × effectiveness × estimated loss − cost, where the loss is 50 + 10 × min(completed trips, 15). It picks, per request, the eligible action with the best benefit after subtracting λ × cost, then keeps the best requests within the capacity (15% of the batch) and the budget (3 EGP per request); λ is chosen per batch to maximise the total estimated benefit. Money values are simulated estimates, not measured profit. Segments were tested and did not improve the decisions, so the final policy does not use them.

## Recommendation
Run the policy as it is: it uses all 426 allowed actions and 96% of the budget on the 2,844 public requests, and its simulated benefit (about 8,311 EGP, an estimate and not profit) is far above contacting the riskiest 15% (about 3,283 EGP) and slightly above the cost-aware baseline (about 8,216 EGP). Do not add customer-segment rules: they did not change the simulated benefit beyond noise. Watch midtown pickups: the model misses most failures there, so operations should look for extra signals (for example driver or area information) before trusting the ranking in that zone type.

## How to reproduce
```
python predict.py --input in.csv --output out.csv                                   # scores any file with the holdout_inputs.csv columns
python policy.py --input in.csv --predictions out.csv --output decisions.csv        # one action per request
jupyter nbconvert --to notebook --execute --inplace team_analysis.ipynb             # re-runs the whole analysis (data pack expected in ../pack)
```
`team_analysis.ipynb` shows the analysis and uses `task3_compare.py`, `cairogo_task4_task5.py`, `reviews.py`, `part2_analysis.py` and `check_decisions.py`.
Every result is collected in `results.json`. Raw data packs are not included in the ZIP.