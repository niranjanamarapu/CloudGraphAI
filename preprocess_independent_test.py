
import os
import pandas as pd
import numpy as np
import joblib

# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = "experiments/independent_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# LOAD INDEPENDENT DATASET
# ==================================================

df = pd.read_csv(
    f"{OUTPUT_DIR}/cloud_metrics.csv",
    keep_default_na=False
)

print("Original dataset shape:", df.shape)

# ==================================================
# DATA QUALITY VALIDATION
# ==================================================

metrics = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

required = [
    "scenario_id",
    "service",
    "hour",
    "anomaly",
    "root_cause",
    "cascade_fault"
] + metrics

for column in required:

    if column not in df.columns:

        raise ValueError(
            f"Missing column: {column}"
        )

    if column != "service":

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

if not np.isfinite(
    df[[c for c in required if c != "service"]]
    .to_numpy(dtype=float)
).all():

    raise ValueError("Invalid numerical values")

keys = ["scenario_id", "service", "hour"]

if df.duplicated(subset=keys).any():

    raise ValueError("Duplicate observations found")

for column in [
    "anomaly",
    "root_cause",
    "cascade_fault"
]:

    if not df[column].isin([0, 1]).all():

        raise ValueError(
            f"Invalid binary labels: {column}"
        )

if not (
    df["root_cause"] + df["cascade_fault"]
    == df["anomaly"]
).all():

    raise ValueError("Inconsistent fault labels")

if set(df["service"].unique()) != set(services):

    raise ValueError("Unexpected cloud services")

# ==================================================
# VERIFY INDEPENDENT SCENARIOS
# ==================================================

original = pd.read_csv(
    "data/realistic_train.csv",
    usecols=["scenario_id"]
)

validation = pd.read_csv(
    "data/realistic_validation.csv",
    usecols=["scenario_id"]
)

previous_test = pd.read_csv(
    "data/realistic_test.csv",
    usecols=["scenario_id"]
)

old_ids = (
    set(original["scenario_id"])
    | set(validation["scenario_id"])
    | set(previous_test["scenario_id"])
)

new_ids = set(df["scenario_id"])

if old_ids.intersection(new_ids):

    raise ValueError(
        "Scenario overlap detected!"
    )

assert len(new_ids) == 200
assert len(df) == 48000
assert new_ids == set(range(10000, 10200))

print("Independent scenario IDs verified.")

# ==================================================
# SORT CHRONOLOGICALLY
# ==================================================

df = df.sort_values(keys).reset_index(drop=True)

groups = df.groupby(
    ["scenario_id", "service"]
)

if not groups["hour"].diff().dropna().eq(1).all():

    raise ValueError("Missing hourly observations")

if not groups.size().eq(48).all():

    raise ValueError("Incomplete service history")

if not df.groupby(
    ["scenario_id", "hour"]
)["service"].nunique().eq(5).all():

    raise ValueError("Incomplete cloud snapshots")

print("Data quality validation passed.")

# ==================================================
# GENERATE FUTURE TARGETS
# ==================================================

for h in range(1, 5):

    df[f"anomaly_next_{h}h"] = (
        groups["anomaly"].shift(-h)
    )

    df[f"root_next_{h}h"] = (
        groups["root_cause"].shift(-h)
    )

    df[f"cascade_next_{h}h"] = (
        groups["cascade_fault"].shift(-h)
    )

    df[f"cost_next_{h}h"] = (
        groups["cost_usd"].shift(-h)
    )

future_columns = [

    f"{target}_next_{h}h"

    for target in [
        "anomaly",
        "root",
        "cascade",
        "cost"
    ]

    for h in range(1, 5)
]

# Remove observations without four future hours

df = df.dropna(
    subset=future_columns
).reset_index(drop=True)

# ==================================================
# SEPARATE PREDICTION TARGETS
# ==================================================

currently_normal = df["anomaly"] == 0

root_columns = [
    f"root_next_{h}h"
    for h in range(1, 5)
]

cascade_columns = [
    f"cascade_next_{h}h"
    for h in range(1, 5)
]

anomaly_columns = [
    f"anomaly_next_{h}h"
    for h in range(1, 5)
]

df["future_root_risk"] = (

    currently_normal &

    (df[root_columns].max(axis=1) == 1)

).astype(int)

df["future_cascade_risk"] = (

    currently_normal &

    (df[cascade_columns].max(axis=1) == 1)

).astype(int)

df["future_anomaly_risk"] = (

    currently_normal &

    (df[anomaly_columns].max(axis=1) == 1)

).astype(int)

# ==================================================
# FAULT TIMING TARGET
# ==================================================

df["future_cascade_timing"] = 0

for h in range(1, 5):

    mask = (

        currently_normal &

        (df["future_cascade_timing"] == 0) &

        (df[f"cascade_next_{h}h"] == 1)

    )

    df.loc[
        mask,
        "future_cascade_timing"
    ] = h

# Verify consistency between timing and risk

assert (
    (df["future_cascade_timing"] > 0).astype(int)
    == df["future_cascade_risk"]
).all()

# ==================================================
# LOAD EXISTING TRAINED SCALER
# ==================================================

scaler = joblib.load(
    "data/realistic_scaler.pkl"
)

scaled_columns = [
    f"{metric}_scaled"
    for metric in metrics
]

# IMPORTANT:
# Only transform. Never fit on independent data.

df[scaled_columns] = scaler.transform(
    df[metrics]
)

print("Original trained scaler applied.")

if not np.isfinite(
    df[scaled_columns].to_numpy()
).all():

    raise ValueError("Invalid scaled features")

# ==================================================
# SAVE INDEPENDENT DATASET
# ==================================================

assert len(df) == 44000

df.to_csv(

    f"{OUTPUT_DIR}/processed_test.csv",

    index=False
)

# ==================================================
# FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)

print("INDEPENDENT DATASET PREPROCESSING")

print("=" * 55)

print(
    "Independent scenarios:",
    df["scenario_id"].nunique()
)

print(
    "Processed records:",
    len(df)
)

print(
    "Cloud snapshots:",
    df[["scenario_id", "hour"]]
    .drop_duplicates().shape[0]
)

print(
    "Cloud services:",
    df["service"].nunique()
)

print("\nScenario overlap: None")

print("New scaler fitted: No")

print("Models retrained: No")

print("Thresholds modified: No")

print("Test labels reserved for final evaluation.")

print("\nSaved to:")

print(
    f"{OUTPUT_DIR}/processed_test.csv"
)

print(
    "\nINDEPENDENT PREPROCESSING COMPLETED!"
)
