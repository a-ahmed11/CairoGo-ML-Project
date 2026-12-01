## Completed work

- Compared Logistic Regression, `HistGradientBoostingClassifier`, fixed-k kNN (`k=25`) and `MLPClassifier` on one chronological split inside `trips.csv`.
- Compared kNN with and without scaling and MLP with and without scaling.
- Reported AUC, Recall@15%, Brier score and the documented relative review-cost proxy for the conventional models.
- Selected the final model using the validation results. The current selected model is `HistGradientBoostingClassifier`.
- Retrained the selected architecture on `trips.csv` plus labelled `recent_labelled.csv`, after applying Member 1's audited distance-unit correction and zone-name mapping.
- Produced `holdout_predictions.csv` for every row in the assigned public holdout input.
- Saved the fitted model and small metadata lookup tables so a scoring script can run without raw training datasets.
- Tested the predictor on requests with unseen customer/driver IDs, new categorical values and missing input values.

## Validation results 

| Model | AUC | Recall@15% | Brier | Relative cost* |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.812142 | 0.391384 | 0.120799 | 3069 |
| HistGradientBoostingClassifier | **0.922820** | **0.660862** | **0.068122** | **1599** |
| kNN, scaled, k=25 | 0.785043 | 0.417965 | 0.128529 | 2924 |
| MLP, scaled, hidden layers (64, 32) | 0.871759 | 0.565536 | 0.097566 | 2119 |
| MLP, unscaled, hidden layers (64, 32) | 0.872224 | 0.549038 | 0.099356 | 2209 |

`knn_scaling = scaled`. The NN decision is `do_not_deploy`: it did not beat HGB on the primary ranking metric or AUC.

The chronological comparison split used the earliest 80% of `trips.csv` for fitting and the latest 20% for validation. The validation boundary is `2026-08-07 07:57:45`; validation contains 5,601 requests. `self_reported_holdout_recall = 0.660862` is taken from this labelled validation set, not from hidden holdout outcomes.

\* **Relative cost definition:** `4 × missed failures + unnecessary reviews within the top 15%`. This follows `policy_notes.md`, which says a missed failure costs about four times an unnecessary review. It is a relative ranking-cost unit, not EGP, simulated benefit, or realised profit.

## Files

- `train_member2.py`: reproducible model comparison, final fit and holdout prediction generation.
- `model_features.py`: request-time feature engineering and model pipeline definitions.
- `predict.py`: scoring CLI; it is a working compatibility wrapper, but Member 4 owns the team's Task 8 predictor/recent-period integration in the supplied role split. Coordinate before merging or replacing it.
- `final_model.joblib`: selected fitted HGB model.
- `customer_lookup.csv`, `driver_lookup.csv`, `zone_lookup.csv`: compact metadata-only lookup tables permitted by the prediction contract.
- `prep_params.json`: Member 1's zone and distance repair parameters, recorded from the pack.
- `holdout_predictions.csv`: final public holdout probabilities, columns exactly `trip_id,p_fail`.
- `results_member2.json`: the Member 2 patch for the corresponding fields in the team's root `results.json`.
- `model_comparison.csv`, `model_metadata.json`, `member2_summary.json`: validation evidence and run metadata.
- `member2_modeling.ipynb`: executed notebook evidence for Tasks 3 and 3b.

## Reproduce

From this folder, using the exact assigned CairoGo pack directory:

```bash
python train_member2.py --pack /path/to/CairoGo_pack_v09 --output-dir .
```

Run the scorer using only its saved model and local lookup files:

```bash
python predict.py --input in.csv --output out.csv
```

The training script checks that the saved predictor reproduces the submitted holdout probabilities exactly (maximum absolute difference recorded as `0.0`). It does not include raw trips, recent labels, holdout inputs, reviews, answer keys, credentials or network access in this bundle.

## Dependencies / integration

The final team package also needs Member 1's audit/missingness results and repairs, Member 3's `segments.csv` and Local-k evidence, Member 4's recent-period repair/NLP/predictor work, and the team's decision/API/dashboard files. In particular, Member 4 should review `model_features.py` and the saved-model interface before finalising Task 8. The current scoring wrapper applies the already documented Member 1 distance and zone repairs; it does not claim to include any additional Member 4 repair that has not yet been supplied.
