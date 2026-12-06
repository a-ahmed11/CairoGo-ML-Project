"""CairoGo final model — readable Python inference module.

This file contains the fitted preprocessing parameters and inference code.
The 220 trained HistGradientBoosting trees are stored separately in
trained_trees.py as ordinary Python tuples. No Base64/pickle/joblib payload is used.

Input to predict_proba must be the engineered 26-feature DataFrame produced
by model_features.engineer_features(). For raw request CSVs, use predict.py,
which calls that feature engineering function before scoring.

Model family: HistGradientBoostingClassifier
Training framework: scikit-learn 1.8.0
Trees: 220
"""
from __future__ import annotations

from typing import Sequence
import math
import numpy as np
import pandas as pd

MODEL_NAME = "HistGradientBoostingClassifier"
MODEL_FRAMEWORK = "Readable Python implementation of fitted HGB inference"
MODEL_BASELINE = -1.37053854149303
MODEL_LEARNING_RATE = 0.07  # Retained for documentation; node values are already scaled.

NUMERIC_FEATURES = ['distance_km',
 'surge_multiplier',
 'est_fare',
 'eta_estimate_min',
 'request_hour',
 'request_dayofweek',
 'request_month',
 'is_weekend',
 'customer_tenure_days',
 'driver_tenure_days',
 'driver_experience_months',
 'driver_rating_avg',
 'pickup_has_metro',
 'dropoff_has_metro']
CATEGORICAL_FEATURES = ['pickup_zone',
 'dropoff_zone',
 'pickup_zone_type',
 'dropoff_zone_type',
 'weather',
 'payment_method',
 'service_level',
 'customer_channel',
 'customer_home_zone',
 'customer_loyalty_tier',
 'driver_vehicle_type',
 'driver_home_zone']
MODEL_INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
NUMERIC_MEDIANS = [9.51122304,
 1.1,
 91.3,
 8.1,
 15.0,
 3.0,
 7.0,
 0.0,
 149.45965277777776,
 121.39222222222222,
 33.0,
 4.55,
 0.0,
 1.0]
NUMERIC_MISSING_INDICATOR_INDICES = [11]
CATEGORICAL_MODES = ['Maadi',
 'Cairo Airport',
 'midtown',
 'midtown',
 'clear',
 'cash',
 'economy',
 'organic',
 'Nasr City',
 'gold',
 'sedan',
 'Dokki']
CATEGORICAL_CATEGORIES = [['6th October',
  'Abdeen',
  'Agouza',
  'Badr City District',
  'Cairo Airport',
  'Dokki',
  'Downtown',
  'Garden City',
  'Heliopolis',
  'Helwan District',
  'Khanka',
  'Maadi',
  'Madinaty District',
  'Mohandessin',
  'Nasr City',
  'New Cairo',
  'Obour',
  'Qalyub',
  'Ramses',
  'Sheikh Zayed',
  'Shorouk',
  'Shubra',
  'Tora',
  'Zamalek'],
 ['6th October',
  'Abdeen',
  'Agouza',
  'Badr City District',
  'Cairo Airport',
  'Dokki',
  'Downtown',
  'Garden City',
  'Heliopolis',
  'Helwan District',
  'Khanka',
  'Maadi',
  'Madinaty District',
  'Mohandessin',
  'Nasr City',
  'New Cairo',
  'Obour',
  'Qalyub',
  'Ramses',
  'Sheikh Zayed',
  'Shorouk',
  'Shubra',
  'Tora',
  'Zamalek'],
 ['airport', 'downtown', 'midtown', 'new_city', 'suburb'],
 ['airport', 'downtown', 'midtown', 'new_city', 'suburb'],
 ['clear', 'dust', 'rain'],
 ['card', 'cash', 'wallet'],
 ['comfort', 'economy', 'premium'],
 ['ads', 'organic', 'referral'],
 ['6th October',
  'Abdeen',
  'Agouza',
  'Badr City District',
  'Cairo Airport',
  'Dokki',
  'Downtown',
  'Garden City',
  'Heliopolis',
  'Helwan District',
  'Khanka',
  'Maadi',
  'Madinaty District',
  'Mohandessin',
  'Nasr City',
  'New Cairo',
  'Obour',
  'Qalyub',
  'Ramses',
  'Sheikh Zayed',
  'Shorouk',
  'Shubra',
  'Tora',
  'Zamalek'],
 ['bronze', 'gold', 'silver'],
 ['hatchback', 'sedan', 'van'],
 ['6th October',
  'Abdeen',
  'Agouza',
  'Badr City District',
  'Cairo Airport',
  'Dokki',
  'Downtown',
  'Garden City',
  'Heliopolis',
  'Helwan District',
  'Khanka',
  'Maadi',
  'Madinaty District',
  'Mohandessin',
  'Nasr City',
  'New Cairo',
  'Obour',
  'Qalyub',
  'Ramses',
  'Sheikh Zayed',
  'Shorouk',
  'Shubra',
  'Tora',
  'Zamalek']]
TRANSFORMED_FEATURE_NAMES = ['distance_km',
 'surge_multiplier',
 'est_fare',
 'eta_estimate_min',
 'request_hour',
 'request_dayofweek',
 'request_month',
 'is_weekend',
 'customer_tenure_days',
 'driver_tenure_days',
 'driver_experience_months',
 'driver_rating_avg',
 'pickup_has_metro',
 'dropoff_has_metro',
 'missingindicator_driver_rating_avg',
 'pickup_zone_6th October',
 'pickup_zone_Abdeen',
 'pickup_zone_Agouza',
 'pickup_zone_Badr City District',
 'pickup_zone_Cairo Airport',
 'pickup_zone_Dokki',
 'pickup_zone_Downtown',
 'pickup_zone_Garden City',
 'pickup_zone_Heliopolis',
 'pickup_zone_Helwan District',
 'pickup_zone_Khanka',
 'pickup_zone_Maadi',
 'pickup_zone_Madinaty District',
 'pickup_zone_Mohandessin',
 'pickup_zone_Nasr City',
 'pickup_zone_New Cairo',
 'pickup_zone_Obour',
 'pickup_zone_Qalyub',
 'pickup_zone_Ramses',
 'pickup_zone_Sheikh Zayed',
 'pickup_zone_Shorouk',
 'pickup_zone_Shubra',
 'pickup_zone_Tora',
 'pickup_zone_Zamalek',
 'dropoff_zone_6th October',
 'dropoff_zone_Abdeen',
 'dropoff_zone_Agouza',
 'dropoff_zone_Badr City District',
 'dropoff_zone_Cairo Airport',
 'dropoff_zone_Dokki',
 'dropoff_zone_Downtown',
 'dropoff_zone_Garden City',
 'dropoff_zone_Heliopolis',
 'dropoff_zone_Helwan District',
 'dropoff_zone_Khanka',
 'dropoff_zone_Maadi',
 'dropoff_zone_Madinaty District',
 'dropoff_zone_Mohandessin',
 'dropoff_zone_Nasr City',
 'dropoff_zone_New Cairo',
 'dropoff_zone_Obour',
 'dropoff_zone_Qalyub',
 'dropoff_zone_Ramses',
 'dropoff_zone_Sheikh Zayed',
 'dropoff_zone_Shorouk',
 'dropoff_zone_Shubra',
 'dropoff_zone_Tora',
 'dropoff_zone_Zamalek',
 'pickup_zone_type_airport',
 'pickup_zone_type_downtown',
 'pickup_zone_type_midtown',
 'pickup_zone_type_new_city',
 'pickup_zone_type_suburb',
 'dropoff_zone_type_airport',
 'dropoff_zone_type_downtown',
 'dropoff_zone_type_midtown',
 'dropoff_zone_type_new_city',
 'dropoff_zone_type_suburb',
 'weather_clear',
 'weather_dust',
 'weather_rain',
 'payment_method_card',
 'payment_method_cash',
 'payment_method_wallet',
 'service_level_comfort',
 'service_level_economy',
 'service_level_premium',
 'customer_channel_ads',
 'customer_channel_organic',
 'customer_channel_referral',
 'customer_home_zone_6th October',
 'customer_home_zone_Abdeen',
 'customer_home_zone_Agouza',
 'customer_home_zone_Badr City District',
 'customer_home_zone_Cairo Airport',
 'customer_home_zone_Dokki',
 'customer_home_zone_Downtown',
 'customer_home_zone_Garden City',
 'customer_home_zone_Heliopolis',
 'customer_home_zone_Helwan District',
 'customer_home_zone_Khanka',
 'customer_home_zone_Maadi',
 'customer_home_zone_Madinaty District',
 'customer_home_zone_Mohandessin',
 'customer_home_zone_Nasr City',
 'customer_home_zone_New Cairo',
 'customer_home_zone_Obour',
 'customer_home_zone_Qalyub',
 'customer_home_zone_Ramses',
 'customer_home_zone_Sheikh Zayed',
 'customer_home_zone_Shorouk',
 'customer_home_zone_Shubra',
 'customer_home_zone_Tora',
 'customer_home_zone_Zamalek',
 'customer_loyalty_tier_bronze',
 'customer_loyalty_tier_gold',
 'customer_loyalty_tier_silver',
 'driver_vehicle_type_hatchback',
 'driver_vehicle_type_sedan',
 'driver_vehicle_type_van',
 'driver_home_zone_6th October',
 'driver_home_zone_Abdeen',
 'driver_home_zone_Agouza',
 'driver_home_zone_Badr City District',
 'driver_home_zone_Cairo Airport',
 'driver_home_zone_Dokki',
 'driver_home_zone_Downtown',
 'driver_home_zone_Garden City',
 'driver_home_zone_Heliopolis',
 'driver_home_zone_Helwan District',
 'driver_home_zone_Khanka',
 'driver_home_zone_Maadi',
 'driver_home_zone_Madinaty District',
 'driver_home_zone_Mohandessin',
 'driver_home_zone_Nasr City',
 'driver_home_zone_New Cairo',
 'driver_home_zone_Obour',
 'driver_home_zone_Qalyub',
 'driver_home_zone_Ramses',
 'driver_home_zone_Sheikh Zayed',
 'driver_home_zone_Shorouk',
 'driver_home_zone_Shubra',
 'driver_home_zone_Tora',
 'driver_home_zone_Zamalek']
TRANSFORMED_FEATURE_COUNT = len(TRANSFORMED_FEATURE_NAMES)

# Each node tuple is:
# (feature_index, threshold, missing_go_left, left_child, right_child, is_leaf, leaf_value)
# Internal nodes use feature_index/threshold/children; leaves use leaf_value.
# The large fitted tree parameters live separately in trained_trees.py.
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_TREES_FILE = Path(__file__).resolve().with_name("trained_trees.py")
_TREES_SPEC = spec_from_file_location("_cairogowork_trained_trees", _TREES_FILE)
if _TREES_SPEC is None or _TREES_SPEC.loader is None:
    raise ImportError(f"Could not load trained tree data: {_TREES_FILE}")
_TREES_MODULE = module_from_spec(_TREES_SPEC)
_TREES_SPEC.loader.exec_module(_TREES_MODULE)
TRAINED_TREES = _TREES_MODULE.TRAINED_TREES
del _TREES_FILE, _TREES_SPEC, _TREES_MODULE, module_from_spec, spec_from_file_location


class CairoGoModel:
    """Prediction interface compatible with the useful part of sklearn API."""

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=MODEL_INPUT_FEATURES)

        missing_columns = [name for name in MODEL_INPUT_FEATURES if name not in X.columns]
        if missing_columns:
            raise ValueError(f"Missing model input features: {missing_columns}")

        n_rows = len(X)
        transformed = np.zeros((n_rows, TRANSFORMED_FEATURE_COUNT), dtype=np.float64)

        # 1) Numeric imputation. The first 14 transformed columns are the
        # imputed numeric features, in NUMERIC_FEATURES order.
        for index, feature in enumerate(NUMERIC_FEATURES):
            values = pd.to_numeric(X[feature], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            missing = np.isnan(values)
            values[missing] = NUMERIC_MEDIANS[index]
            transformed[:, index] = values

        # 2) SimpleImputer(add_indicator=True) appended one indicator column
        # for driver_rating_avg, because that field had missing values at fit.
        indicator_start = len(NUMERIC_FEATURES)
        for offset, feature_index in enumerate(NUMERIC_MISSING_INDICATOR_INDICES):
            feature = NUMERIC_FEATURES[feature_index]
            original = pd.to_numeric(X[feature], errors="coerce").to_numpy(dtype=np.float64)
            transformed[:, indicator_start + offset] = np.isnan(original).astype(np.float64)

        # 3) Most-frequent categorical imputation followed by OneHotEncoder.
        category_start = indicator_start + len(NUMERIC_MISSING_INDICATOR_INDICES)
        current_column = category_start
        for feature, mode, known_categories in zip(
            CATEGORICAL_FEATURES, CATEGORICAL_MODES, CATEGORICAL_CATEGORIES
        ):
            values = X[feature].astype(object).to_numpy(copy=True)
            missing_mask = pd.isna(values)
            values[missing_mask] = mode

            # Unknown categories intentionally produce all-zero one-hot values,
            # matching OneHotEncoder(handle_unknown="ignore").
            for category in known_categories:
                transformed[:, current_column] = (values == category).astype(np.float64)
                current_column += 1

        if current_column != TRANSFORMED_FEATURE_COUNT:
            raise RuntimeError(
                f"Feature transformation produced {current_column} columns; "
                f"expected {TRANSFORMED_FEATURE_COUNT}."
            )
        return transformed

    @staticmethod
    def _tree_value(tree: Sequence[tuple], row: np.ndarray) -> float:
        node_index = 0
        while True:
            feature_index, threshold, missing_go_left, left, right, is_leaf, value = tree[node_index]
            if is_leaf:
                return value

            feature_value = row[feature_index]
            if math.isnan(float(feature_value)):
                go_left = missing_go_left
            else:
                go_left = feature_value <= threshold
            node_index = left if go_left else right

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        """Return the raw HGB decision scores before sigmoid conversion."""
        matrix = self._transform(X)
        scores = np.full(matrix.shape[0], MODEL_BASELINE, dtype=np.float64)
        for tree in TRAINED_TREES:
            for row_index, row in enumerate(matrix):
                scores[row_index] += self._tree_value(tree, row)
        return scores

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return columns [P(success), P(failure)] for classes [0, 1]."""
        scores = self.decision_function(X)
        # Numerically stable sigmoid.
        probabilities = np.empty_like(scores)
        positive = scores >= 0
        probabilities[positive] = 1.0 / (1.0 + np.exp(-scores[positive]))
        exp_scores = np.exp(scores[~positive])
        probabilities[~positive] = exp_scores / (1.0 + exp_scores)
        return np.column_stack((1.0 - probabilities, probabilities))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class labels: 0=successful request, 1=failed request."""
        return (self.decision_function(X) > 0.0).astype(np.int64)

    def get_feature_names_out(self) -> np.ndarray:
        """Return the 139 feature names after preprocessing."""
        return np.asarray(TRANSFORMED_FEATURE_NAMES, dtype=object)


def load_model() -> CairoGoModel:
    """Create the self-contained model; no external model artifact is loaded."""
    return CairoGoModel()


# Convenient pre-instantiated model for simple scripts.
model = CairoGoModel()


if __name__ == "__main__":
    print(f"Model: {MODEL_NAME}")
    print(f"Trees: {len(TRAINED_TREES)}")
    print(f"Input features: {len(MODEL_INPUT_FEATURES)}")
    print(f"Transformed features: {TRANSFORMED_FEATURE_COUNT}")
    print("This module is ready to import from predict.py.")
