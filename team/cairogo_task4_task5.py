"""Reproducible, stand-alone working analysis for CairoGo Parts 1 Tasks 4 and 5.

Outputs are written only to --output-dir; the repository is not modified.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


K_GRID = (3, 5, 9, 15, 25)
MAX_LOCAL_TRAIN = 8000
LOCAL_SEED = 4209
SEGMENT_SEEDS = (17, 29, 43, 61, 89)
SEGMENT_FEATURES = [
    "request_count",
    "failure_rate",
    "mean_distance_km",
    "mean_est_fare",
    "mean_eta_estimate_min",
    "mean_surge_multiplier",
]


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def repair_requests(trips: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    data = trips.copy()
    data["request_ts"] = pd.to_datetime(data["request_ts"], errors="coerce")
    zone_map = params.get("zone_map", {})
    for column in ("pickup_zone", "dropoff_zone"):
        data[column] = data[column].replace(zone_map)
    shift_day = pd.Timestamp(params["shift_day"])
    after_shift = data["request_ts"].ge(shift_day)
    data.loc[after_shift, "distance_km"] = (
        pd.to_numeric(data.loc[after_shift, "distance_km"], errors="coerce")
        * float(params["miles_to_km"])
    )
    return data


def make_segments(
    trips: pd.DataFrame,
    zones: pd.DataFrame,
    params: dict[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    data = repair_requests(trips, params)
    numeric = [
        "distance_km",
        "est_fare",
        "eta_estimate_min",
        "surge_multiplier",
        "request_failed",
    ]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    customer_features = (
        data.groupby("customer_id", sort=True)
        .agg(
            request_count=("trip_id", "size"),
            failure_rate=("request_failed", "mean"),
            mean_distance_km=("distance_km", "mean"),
            mean_est_fare=("est_fare", "mean"),
            mean_eta_estimate_min=("eta_estimate_min", "mean"),
            mean_surge_multiplier=("surge_multiplier", "mean"),
        )
        .reset_index()
    )
    if customer_features.empty:
        raise ValueError("No customer rows were found in trips.csv.")

    raw_features = customer_features[SEGMENT_FEATURES].copy()
    raw_features["request_count"] = np.log1p(raw_features["request_count"])
    raw_features = raw_features.replace([np.inf, -np.inf], np.nan)
    raw_features = raw_features.fillna(raw_features.median()).fillna(0.0)
    scaled = StandardScaler().fit_transform(raw_features)

    viable: list[dict[str, Any]] = []
    labels_by_k: dict[int, list[np.ndarray]] = {}
    for k in range(2, 11):
        labels_for_k = []
        valid = True
        silhouette_values = []
        for seed in SEGMENT_SEEDS:
            model = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = model.fit_predict(scaled)
            proportions = np.bincount(labels, minlength=k) / len(labels)
            if proportions.min() < 0.02 or proportions.max() > 0.80:
                valid = False
                break
            labels_for_k.append(labels)
            silhouette_values.append(
                float(
                    silhouette_score(
                        scaled,
                        labels,
                        sample_size=min(2000, len(labels)),
                        random_state=seed,
                    )
                )
            )
        if not valid:
            continue
        labels_by_k[k] = labels_for_k
        pairwise_ari = [
            adjusted_rand_score(labels_for_k[i], labels_for_k[j])
            for i in range(len(labels_for_k))
            for j in range(i + 1, len(labels_for_k))
        ]
        viable.append(
            {
                "k": k,
                "silhouette": float(np.mean(silhouette_values)),
                "silhouette_std": float(np.std(silhouette_values, ddof=1)),
                "stability_ari": float(np.mean(pairwise_ari)),
            }
        )
    if not viable:
        raise RuntimeError("No K-means solution met the 2%-80% cluster-size requirement.")

    selected = max(viable, key=lambda row: (row["silhouette"], row["stability_ari"], -row["k"]))
    chosen_k = int(selected["k"])
    final_model = KMeans(n_clusters=chosen_k, n_init=10, random_state=SEGMENT_SEEDS[0])
    customer_features["cluster"] = final_model.fit_predict(scaled).astype(int)
    customer_features[["customer_id", "cluster"]].to_csv(
        output_dir / "segments.csv", index=False
    )

    zone_types = zones.set_index("zone_name")["zone_type"].to_dict()
    zone_types.update(
        {
            str(row.legacy_name): str(row.zone_type)
            for row in zones.itertuples(index=False)
            if pd.notna(row.legacy_name)
        }
    )
    data["pickup_zone_type"] = data["pickup_zone"].map(zone_types).fillna("unknown")
    customer_zone_type = (
        data.groupby("customer_id")["pickup_zone_type"]
        .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else "unknown")
        .rename("pickup_zone_type")
    )
    customer_features = customer_features.join(customer_zone_type, on="customer_id")

    interpretations: dict[str, str] = {}
    cluster_profile = customer_features.groupby("cluster")[SEGMENT_FEATURES].mean()
    all_profile = customer_features[SEGMENT_FEATURES].mean()
    for cluster, row in cluster_profile.iterrows():
        count = int((customer_features["cluster"] == cluster).sum())
        share = count / len(customer_features)
        interpretations[str(int(cluster))] = (
            f"Cluster {int(cluster)} is {'high' if row['request_count'] > all_profile['request_count'] else 'low'}-activity "
            f"with {count} customers ({share:.1%}), mean {row['request_count']:.1f} requests, "
            f"failure rate {row['failure_rate']:.1%}, and average fare {row['mean_est_fare']:.1f}."
        )

    segmentation = {
        "method": "KMeans on six customer aggregates; log1p request count and standard-scaled features",
        "k": chosen_k,
        "features": SEGMENT_FEATURES,
        "scaled": True,
        "silhouette": selected["silhouette"],
        "stability_ari": selected["stability_ari"],
        "stability_method": (
            f"Mean pairwise adjusted Rand index over {len(SEGMENT_SEEDS)} reruns "
            "with different fixed random seeds"
        ),
        "candidate_diagnostics": viable,
        "cluster_shares": {
            str(int(cluster)): float(share)
            for cluster, share in customer_features["cluster"].value_counts(normalize=True).sort_index().items()
        },
    }
    return segmentation, interpretations


def risk_cost(y_true: np.ndarray, probability: np.ndarray) -> float:
    predicted = probability >= 0.2
    false_negative = int(np.sum((y_true == 1) & ~predicted))
    false_positive = int(np.sum((y_true == 0) & predicted))
    return float((4 * false_negative + false_positive) / len(y_true))


def evenly_sample_train_indices(indices: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    if len(indices) <= maximum:
        return indices
    rng = np.random.default_rng(seed)
    chosen = np.sort(rng.choice(indices, size=maximum, replace=False))
    return chosen


def choose_fixed_k(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_inner: np.ndarray,
    y_inner: np.ndarray,
) -> tuple[int, dict[str, float]]:
    max_k = max(K_GRID)
    neighbors = NearestNeighbors(n_neighbors=max_k, n_jobs=-1).fit(x_train)
    neighbor_ids = neighbors.kneighbors(x_inner, return_distance=False)
    scores = {}
    for k in K_GRID:
        probability = y_train[neighbor_ids[:, :k]].mean(axis=1)
        scores[k] = risk_cost(y_inner, probability)
    selected = min(K_GRID, key=lambda k: (scores[k], k))
    return selected, {str(k): scores[k] for k in K_GRID}


def local_consensus_predictions(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_k = max(K_GRID)
    train_nn = NearestNeighbors(n_neighbors=max_k, n_jobs=-1).fit(x_train)
    train_neighbors = train_nn.kneighbors(return_distance=False)

    loo_error = np.empty((len(y_train), len(K_GRID)), dtype=np.float32)
    for column, k in enumerate(K_GRID):
        loo_probability = y_train[train_neighbors[:, :k]].mean(axis=1)
        loo_prediction = loo_probability > 0.5
        loo_error[:, column] = loo_prediction != y_train.astype(bool)

    # Each point selects k from errors on its nearest neighbors, not its own label.
    local_errors = loo_error[train_neighbors].mean(axis=1)
    selected_positions = local_errors.argmin(axis=1)
    selected_k = np.asarray(K_GRID, dtype=int)[selected_positions]

    consensus = np.empty(len(y_train), dtype=np.float32)
    for i, k in enumerate(selected_k):
        consensus[i] = (
            2.0 * y_train[i] + y_train[train_neighbors[i, :k]].sum()
        ) / (2.0 + k)

    valid_nn = NearestNeighbors(n_neighbors=3, n_jobs=-1).fit(x_train)
    valid_neighbors = valid_nn.kneighbors(x_valid, return_distance=False)
    neighbor_consensus = consensus[valid_neighbors]
    probability = neighbor_consensus.mean(axis=1)
    return probability, selected_k, neighbor_consensus


def local_k_evaluation(
    trips: pd.DataFrame,
    zones: pd.DataFrame,
    params: dict[str, Any],
    feature_dir: Path,
    pack_dir: Path,
) -> dict[str, Any]:
    sys.path.insert(0, str(feature_dir))
    from model_features import make_model_pipelines, engineer_features

    data = repair_requests(trips, params)
    data["request_failed"] = pd.to_numeric(data["request_failed"], errors="coerce")
    data = data.dropna(subset=["request_ts", "request_failed"]).sort_values(
        ["request_ts", "trip_id"], kind="mergesort"
    ).reset_index(drop=True)
    request_columns = [
        "trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone",
        "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "weather",
        "payment_method", "service_level",
    ]
    raw_requests = trips.set_index("trip_id", drop=False)
    if not raw_requests.index.is_unique:
        raise ValueError("trip_id must be unique to align raw requests with repaired rows.")
    feature_requests = raw_requests.loc[data["trip_id"], request_columns].reset_index(drop=True)

    feature_dir = Path(feature_dir)
    customers = pd.read_csv(
        pack_dir / "customers.csv",
        usecols=["customer_id", "signup_date", "channel", "home_zone", "loyalty_tier"],
    )
    drivers = pd.read_csv(
        pack_dir / "drivers.csv",
        usecols=[
            "driver_id", "join_date", "vehicle_type", "experience_months",
            "home_zone", "rating_avg",
        ],
    )
    zone_lookup = zones[["zone_name", "legacy_name", "zone_type", "has_metro"]].copy()
    raw_params = params.copy()
    features = engineer_features(feature_requests, customers, drivers, zone_lookup, raw_params)
    labels = data["request_failed"].to_numpy(dtype=int)
    times = data["request_ts"].to_numpy()
    zones_by_name = zones.set_index("zone_name")["zone_type"].to_dict()
    zones_by_name.update(
        {
            str(row.legacy_name): str(row.zone_type)
            for row in zones.itertuples(index=False)
            if pd.notna(row.legacy_name)
        }
    )
    pickup_zone_type = data["pickup_zone"].map(zones_by_name).fillna("unknown").to_numpy()

    n = len(data)
    first_boundary = int(n * 0.50)
    fold_size = (n - first_boundary) // 5
    if fold_size < 1:
        raise ValueError("Not enough trips for five forward-in-time validation windows.")
    folds = []
    all_errors: list[dict[str, Any]] = []
    fold_k_means: list[dict[str, float]] = []
    misclassified: list[dict[str, Any]] = []

    for fold in range(5):
        train_end = first_boundary + fold * fold_size
        valid_end = n if fold == 4 else first_boundary + (fold + 1) * fold_size
        train_idx = np.arange(train_end)
        valid_idx = np.arange(train_end, valid_end)
        sampled_idx = evenly_sample_train_indices(
            train_idx, MAX_LOCAL_TRAIN, LOCAL_SEED + fold
        )
        inner_end = max(1, int(len(sampled_idx) * 0.80))
        inner_train_idx = sampled_idx[:inner_end]
        inner_valid_idx = sampled_idx[inner_end:]
        if len(inner_valid_idx) == 0:
            raise ValueError("Inner chronological split produced no validation rows.")

        model_template = make_model_pipelines(k=max(K_GRID))
        preprocessor = model_template["knn_scaled"].named_steps["prep"]
        x_inner_train = preprocessor.fit_transform(features.iloc[inner_train_idx])
        x_inner_valid = preprocessor.transform(features.iloc[inner_valid_idx])
        selected_fixed_k, inner_scores = choose_fixed_k(
            np.asarray(x_inner_train, dtype=np.float32),
            labels[inner_train_idx],
            np.asarray(x_inner_valid, dtype=np.float32),
            labels[inner_valid_idx],
        )

        full_preprocessor = make_model_pipelines(k=max(K_GRID))["knn_scaled"].named_steps["prep"]
        x_train = full_preprocessor.fit_transform(features.iloc[sampled_idx])
        x_valid = full_preprocessor.transform(features.iloc[valid_idx])
        x_train = np.asarray(x_train, dtype=np.float32)
        x_valid = np.asarray(x_valid, dtype=np.float32)
        y_train = labels[sampled_idx]
        y_valid = labels[valid_idx]

        fixed_nn = NearestNeighbors(n_neighbors=selected_fixed_k, n_jobs=-1).fit(x_train)
        fixed_neighbors = fixed_nn.kneighbors(x_valid, return_distance=False)
        fixed_probability = y_train[fixed_neighbors].mean(axis=1)
        local_probability, selected_k, neighbor_consensus = local_consensus_predictions(
            x_train, y_train, x_valid
        )

        fixed_cost = risk_cost(y_valid, fixed_probability)
        local_cost = risk_cost(y_valid, local_probability)
        delta = local_cost - fixed_cost
        folds.append(
            {
                "fold": fold + 1,
                "train_end": str(pd.Timestamp(times[train_end - 1])),
                "validation_start": str(pd.Timestamp(times[valid_idx[0]])),
                "validation_end": str(pd.Timestamp(times[valid_idx[-1]])),
                "train_rows": int(len(train_idx)),
                "training_rows_used": int(len(sampled_idx)),
                "validation_rows": int(len(valid_idx)),
                "selected_fixed_k": int(selected_fixed_k),
                "fixed_k_inner_costs": inner_scores,
                "fixed_k_cost": fixed_cost,
                "local_k_cost": local_cost,
                "delta_cost": delta,
            }
        )
        fold_k_means.append(
            {
                str(zone_type): float(selected_k[pickup_zone_type[sampled_idx] == zone_type].mean())
                for zone_type in sorted(set(pickup_zone_type[sampled_idx]))
            }
        )
        for local_index in np.flatnonzero(
            ((y_valid == 1) & (local_probability < 0.2))
            | ((y_valid == 0) & (local_probability >= 0.2))
        ):
            global_index = int(valid_idx[local_index])
            truth = int(y_valid[local_index])
            probability = float(local_probability[local_index])
            neighbor_scores = ", ".join(
                f"{score:.3f}" for score in neighbor_consensus[local_index]
            )
            reason = (
                f"The request failed (true label 1) but scored {probability:.3f}, below 0.2; "
                f"its three nearest training consensus scores were {neighbor_scores}, "
                "so the local neighborhood understated its risk."
                if truth == 1
                else f"The request completed (true label 0) but scored {probability:.3f}, at or above 0.2; "
                f"its three nearest training consensus scores were {neighbor_scores}, "
                "so the local neighborhood overstated its risk."
            )
            misclassified.append(
                {
                    "trip_id": int(data.iloc[global_index]["trip_id"]),
                    "true_label": truth,
                    "p_fail": probability,
                    "selected_neighbor_k_mean": float(selected_k.mean()),
                    "reason": reason,
                }
            )

    deltas = np.asarray([row["delta_cost"] for row in folds], dtype=float)
    mean_delta = float(deltas.mean())
    std_delta = float(deltas.std(ddof=1))
    claim = (
        "improves" if mean_delta < -2 * std_delta
        else "worse" if mean_delta > 2 * std_delta
        else "no_difference"
    )
    zone_types = sorted({key for fold_map in fold_k_means for key in fold_map})
    mean_k_by_zone_type = {
        zone_type: float(
            np.mean([fold_map[zone_type] for fold_map in fold_k_means if zone_type in fold_map])
        )
        for zone_type in zone_types
    }
    cases = []
    seen = set()
    for case in sorted(misclassified, key=lambda item: abs(item["p_fail"] - 0.2), reverse=True):
        if case["trip_id"] in seen:
            continue
        seen.add(case["trip_id"])
        cases.append(case)
        if len(cases) == 3:
            break
    if len(cases) < 3:
        raise RuntimeError("The validation folds did not produce three unique Local-k errors.")

    return {
        "k_selected_on": "train_only",
        "n_resamples": 5,
        "delta_cost_mean": mean_delta,
        "delta_cost_std": std_delta,
        "claim": claim,
        "mean_k_by_zone_type": mean_k_by_zone_type,
        "failure_case_trip_ids": [int(item["trip_id"]) for item in cases],
        "failure_reasons": [item["reason"] for item in cases],
        "k_grid": list(K_GRID),
        "local_neighborhood_size": max(K_GRID),
        "prediction_neighbors_r": 3,
        "cost_definition": "(4 * FN + FP) / validation_rows at p_fail >= 0.2",
        "training_sample_cap": MAX_LOCAL_TRAIN,
        "training_sample_method": (
            "Uniform random sample without replacement from each chronological training window; "
            "same sampled rows used for fixed-k and Local-k"
        ),
        "local_k_definition": (
            "Per point, choose k minimizing mean leave-one-out error of its nearest max-grid "
            "training neighbors (excluding the point itself); consensus=(2*y_i+sum neighbor labels)/(2+k_i); "
            "predict by averaging consensus of the three nearest training points"
        ),
        "folds": folds,
        "failure_cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--prep-params", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trips = pd.read_csv(args.pack / "trips.csv")
    zones = pd.read_csv(args.pack / "zones.csv")
    params = load_json(args.prep_params)
    segmentation, interpretations = make_segments(trips, zones, params, args.output_dir)
    local_k = local_k_evaluation(trips, zones, params, args.feature_dir, args.pack)
    results = {
        "segmentation": segmentation,
        "segment_interpretations": interpretations,
        "local_k": local_k,
    }
    (args.output_dir / "task4_task5_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
