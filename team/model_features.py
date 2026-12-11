from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

REQUEST_COLUMNS = [
    "trip_id", "customer_id", "driver_id", "request_ts", "pickup_zone", "dropoff_zone",
    "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min", "weather",
    "payment_method", "service_level",
]

NUMERIC_FEATURES = [
    "distance_km", "surge_multiplier", "est_fare", "eta_estimate_min",
    "request_hour", "request_dayofweek", "request_month", "is_weekend",
    "customer_tenure_days", "driver_tenure_days", "driver_experience_months",
    "driver_rating_avg", "pickup_has_metro", "dropoff_has_metro",
]

CATEGORICAL_FEATURES = [
    "pickup_zone", "dropoff_zone", "pickup_zone_type", "dropoff_zone_type",
    "weather", "payment_method", "service_level", "customer_channel",
    "customer_home_zone", "customer_loyalty_tier", "driver_vehicle_type",
    "driver_home_zone",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_lookup_tables(pack_dir: str | Path, output_dir: str | Path) -> Dict[str, pd.DataFrame]:
    """Create the small metadata lookups permitted by the prediction contract."""
    pack_dir, output_dir = Path(pack_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    customers = pd.read_csv(pack_dir / "customers.csv")[[
        "customer_id", "signup_date", "channel", "home_zone", "loyalty_tier"
    ]].copy()
    drivers = pd.read_csv(pack_dir / "drivers.csv")[[
        "driver_id", "join_date", "vehicle_type", "experience_months", "home_zone", "rating_avg"
    ]].copy()
    zones = pd.read_csv(pack_dir / "zones.csv")[[
        "zone_name", "legacy_name", "zone_type", "has_metro"
    ]].copy()

    customers.to_csv(output_dir / "customer_lookup.csv", index=False)
    drivers.to_csv(output_dir / "driver_lookup.csv", index=False)
    zones.to_csv(output_dir / "zone_lookup.csv", index=False)

    rating_median = pd.to_numeric(drivers["rating_avg"], errors="coerce").median()
    legacy = zones.dropna(subset=["legacy_name"]).copy()
    zone_map = {
        str(row.legacy_name): str(row.zone_name)
        for row in legacy.itertuples(index=False)
        if str(row.legacy_name) != str(row.zone_name)
    }
    params = {
        "zone_map": zone_map,
        "shift_field": "distance_km",
        "shift_day": "2026-08-30",
        "miles_to_km": 1.609344,
        "rating_median": float(rating_median) if pd.notna(rating_median) else 4.55,
    }
    (output_dir / "prep_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    return {"customers": customers, "drivers": drivers, "zones": zones}


def load_lookups(repo_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    repo_dir = Path(repo_dir)
    customers = pd.read_csv(repo_dir / "customer_lookup.csv")
    drivers = pd.read_csv(repo_dir / "driver_lookup.csv")
    zones = pd.read_csv(repo_dir / "zone_lookup.csv")
    params = json.loads((repo_dir / "prep_params.json").read_text(encoding="utf-8"))
    return customers, drivers, zones, params


def engineer_features(
    requests: pd.DataFrame,
    customers: pd.DataFrame,
    drivers: pd.DataFrame,
    zones: pd.DataFrame,
    params: dict,
) -> pd.DataFrame:
    """Transform raw request-time inputs to model features; safe for unseen IDs/categories."""
    missing = [c for c in REQUEST_COLUMNS if c not in requests.columns]
    if missing:
        raise ValueError(f"Input is missing required request columns: {missing}")

    df = requests[REQUEST_COLUMNS].copy()
    df["request_ts"] = pd.to_datetime(df["request_ts"], errors="coerce")

    # Robustness for raw/unusual input: force a predictable type for every raw column so a
    # fully-empty column, text in a number column, or ints in a float column cannot crash.
    for col in ["distance_km", "surge_multiplier", "est_fare", "eta_estimate_min"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in ["pickup_zone", "dropoff_zone", "weather", "payment_method", "service_level"]:
        df[col] = df[col].astype("object")

    # Member 1's audited repairs: legacy zone-name aliases and miles-to-km shift.
    zone_map = params.get("zone_map", {})
    # .replace() on an all-empty text column turns it back into float64 in pandas 2.x, which breaks the
    # zone merge below; .astype("object") after each replace keeps the type stable on every pandas version.
    df["pickup_zone"] = df["pickup_zone"].replace(zone_map).astype("object")
    df["dropoff_zone"] = df["dropoff_zone"].replace(zone_map).astype("object")

    shift_day = pd.Timestamp(params.get("shift_day", "2026-08-30"))
    unit_factor = float(params.get("miles_to_km", 1.609344))
    # Rows whose timestamp is missing/unreadable are treated as AFTER the shift: new requests
    # arrive after the app release, so assuming "recent" is the safe default.
    after_shift = df["request_ts"].ge(shift_day) | df["request_ts"].isna()
    df.loc[after_shift, "distance_km"] = pd.to_numeric(
        df.loc[after_shift, "distance_km"], errors="coerce"
    ) * unit_factor

    # Attach static customer and driver attributes known at request time.
    customer_meta = customers.rename(columns={
        "channel": "customer_channel",
        "home_zone": "customer_home_zone",
        "loyalty_tier": "customer_loyalty_tier",
    }).copy()
    driver_meta = drivers.rename(columns={
        "vehicle_type": "driver_vehicle_type",
        "home_zone": "driver_home_zone",
        "experience_months": "driver_experience_months",
        "rating_avg": "driver_rating_avg",
    }).copy()
    df = df.merge(customer_meta, on="customer_id", how="left", validate="many_to_one")
    df = df.merge(driver_meta, on="driver_id", how="left", validate="many_to_one")
    df["customer_home_zone"] = df["customer_home_zone"].replace(zone_map).astype("object")
    df["driver_home_zone"] = df["driver_home_zone"].replace(zone_map).astype("object")

    # Zone descriptors are joined after the legacy-name repair.
    zone_meta = zones[["zone_name", "zone_type", "has_metro"]].drop_duplicates("zone_name")
    pickup_meta = zone_meta.rename(columns={
        "zone_name": "pickup_zone", "zone_type": "pickup_zone_type", "has_metro": "pickup_has_metro"
    })
    dropoff_meta = zone_meta.rename(columns={
        "zone_name": "dropoff_zone", "zone_type": "dropoff_zone_type", "has_metro": "dropoff_has_metro"
    })
    df = df.merge(pickup_meta, on="pickup_zone", how="left", validate="many_to_one")
    df = df.merge(dropoff_meta, on="dropoff_zone", how="left", validate="many_to_one")

    # Ages are measured relative to each request, never from the current date.
    signup = pd.to_datetime(df.pop("signup_date"), errors="coerce")
    joined = pd.to_datetime(df.pop("join_date"), errors="coerce")
    request_ts = df["request_ts"]
    df["customer_tenure_days"] = (request_ts - signup).dt.total_seconds() / 86400.0
    df["driver_tenure_days"] = (request_ts - joined).dt.total_seconds() / 86400.0
    df.loc[df["customer_tenure_days"] < 0, "customer_tenure_days"] = np.nan
    df.loc[df["driver_tenure_days"] < 0, "driver_tenure_days"] = np.nan

    df["request_hour"] = request_ts.dt.hour
    df["request_dayofweek"] = request_ts.dt.dayofweek
    df["request_month"] = request_ts.dt.month
    df["is_weekend"] = request_ts.dt.dayofweek.isin([4, 5]).astype(float)

    # Numeric coercion keeps unusual requests valid; the pipeline imputes remaining missing values.
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")
        df[col] = df[col].where(df[col].notna(), np.nan)

    features = df[FEATURE_COLUMNS].copy()
    return features


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    if scale_numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ])
    else:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)


def make_model_pipelines(k: int = 25) -> dict:
    """Return reproducible model pipelines for the required comparison."""
    return {
        "logistic": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(C=1.0, max_iter=1600, solver="lbfgs", random_state=42)),
        ]),
        "hgb": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.07,
                max_iter=220,
                max_leaf_nodes=31,
                min_samples_leaf=35,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=42,
            )),
        ]),
        "knn_scaled": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", KNeighborsClassifier(n_neighbors=k, weights="distance", p=2, n_jobs=-1)),
        ]),
        "knn_unscaled": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", KNeighborsClassifier(n_neighbors=k, weights="distance", p=2, n_jobs=-1)),
        ]),
        "nn_scaled": Pipeline([
            ("prep", _preprocessor(scale_numeric=True)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                alpha=0.001, batch_size=256, learning_rate_init=0.001,
                max_iter=250, early_stopping=True, validation_fraction=0.10,
                n_iter_no_change=15, random_state=42,
            )),
        ]),
        "nn_unscaled": Pipeline([
            ("prep", _preprocessor(scale_numeric=False)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
                alpha=0.001, batch_size=256, learning_rate_init=0.001,
                max_iter=250, early_stopping=True, validation_fraction=0.10,
                n_iter_no_change=15, random_state=42,
            )),
        ]),
    }