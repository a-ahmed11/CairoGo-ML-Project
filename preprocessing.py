"""
preprocessing.py - CairoGo Data Audit & Cleaning Pipeline
Tasks: Join Repair, Unit Shift, Data Leakage Removal, Missingness Analysis
"""

import pandas as pd
import numpy as np

def load_raw_datasets(
    trips_path="trips.csv",
    zones_path="zones.csv",
    drivers_path="drivers.csv",
    customers_path="customers.csv",
):
    """Loads raw unedited CairoGo CSV datasets into Pandas DataFrames."""
    trips = pd.read_csv(trips_path)
    zones = pd.read_csv(zones_path)
    drivers = pd.read_csv(drivers_path)
    customers = pd.read_csv(customers_path)
    return trips, zones, drivers, customers

def fix_zone_joins(trips_df, zones_df):
    """
    Task 1.1: Fix Join Loss
    Maps legacy/revised zone names in trips to match current zone_name in zones.csv.
    """
    df = trips_df.copy()

    # Map legacy_name -> current zone_name
    legacy_map = zones_df.set_index("legacy_name")["zone_name"].to_dict()

    if "pickup_zone" in df.columns:
        df["pickup_zone"] = df["pickup_zone"].replace(legacy_map)
    if "dropoff_zone" in df.columns:
        df["dropoff_zone"] = df["dropoff_zone"].replace(legacy_map)

    return df

def fix_unit_shift(trips_df, shift_day, shift_field="est_fare", scale_factor=1000.0):
    """
    Task 1.2: Unit Shift Detection & Repair
    Adjusts measurement values after the app update release date.
    """
    df = trips_df.copy()
    if "request_ts" in df.columns:
        df["request_ts"] = pd.to_datetime(df["request_ts"])
        shift_date = pd.to_datetime(shift_day)

        # Scale records starting from the estimated shift day
        mask = df["request_ts"] >= shift_date
        df.loc[mask, shift_field] = df.loc[mask, shift_field] / scale_factor

    return df

def remove_leakage_columns(df):
    """
    Task 1.3: Data Leakage Removal
    Drops columns recorded AFTER request time (from data_dictionary.md).
    """
    post_request_cols = [
        "actual_trip_time_min",
        "cancel_reason",
        "trip_rating",
        "support_ticket_flag",
    ]
    cols_to_drop = [col for col in post_request_cols if col in df.columns]
    return df.drop(columns=cols_to_drop)

def handle_missingness(trips_merged_df):
    """
    Task 2: Missingness Analysis & Imputation
    Adds missingness indicator flags for weather and driver rating_avg.
    """
    df = trips_merged_df.copy()

    # 1. Weather missingness indicator & fill
    if "weather" in df.columns:
        df["weather_is_missing"] = df["weather"].isna().astype(int)
        df["weather"] = df["weather"].fillna("Missing")

    # 2. Driver rating missingness indicator & median fill
    if "rating_avg" in df.columns:
        df["driver_rating_is_missing"] = df["rating_avg"].isna().astype(int)
        median_rating = df["rating_avg"].median()
        df["rating_avg"] = df["rating_avg"].fillna(median_rating)

    return df

def preprocess_cairogo_pipeline(
    trips_path="trips.csv",
    zones_path="zones.csv",
    drivers_path="drivers.csv",
    customers_path="customers.csv",
    shift_day="2026-03-15",
):
    """
    Master Preprocessing Pipeline.
    Used across team_analysis.ipynb and predict.py for scoring holdout data.
    """
    # 1. Load data
    trips, zones, drivers, customers = load_raw_datasets(
        trips_path, zones_path, drivers_path, customers_path
    )

    # 2. Fix legacy zone names
    trips_clean = fix_zone_joins(trips, zones)

    # 3. Fix unit shift
    trips_clean = fix_unit_shift(trips_clean, shift_day=shift_day)

    # 4. Remove post-request leakage columns
    trips_clean = remove_leakage_columns(trips_clean)

    # 5. Merge relational tables
    merged = trips_clean.merge(
        zones, left_on="pickup_zone", right_on="zone_name", how="left"
    )
    merged = merged.merge(drivers, on="driver_id", how="left")
    merged = merged.merge(customers, on="customer_id", how="left")

    # 6. Handle missing values
    final_df = handle_missingness(merged)

    return final_df

if __name__ == "__main__":
    print("Testing CairoGo Preprocessing Pipeline...")
    df_clean = preprocess_cairogo_pipeline()
    print(f"Pipeline executed successfully! Clean shape: {df_clean.shape}")
```

---

