
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==================================================
# LOAD VERSION 2 DATASET
# ==================================================

df = pd.read_csv(
    "data/realistic_cloud_metrics.csv",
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

required = [
    "scenario_id",
    "service",
    "hour",
    "anomaly",
    "root_cause",
    "cascade_fault"
] + metrics

for column in required:
    if column != "service":
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )

if not np.isfinite(
    df[[c for c in required if c != "service"]]
    .to_numpy(dtype=float)
).all():
    raise ValueError("Invalid numerical values")

keys = ["scenario_id", "service", "hour"]

if df.duplicated(subset=keys).any():
    raise ValueError("Duplicate observations found")

if not (
    df["root_cause"] + df["cascade_fault"]
    == df["anomaly"]
).all():
    raise ValueError("Inconsistent fault labels")

df = df.sort_values(keys).reset_index(drop=True)

groups = df.groupby(
    ["scenario_id", "service"]
)

# Verify continuous hourly observations
if not groups["hour"].diff().dropna().eq(1).all():
    raise ValueError("Missing hourly observations")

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
        "anomaly", "root", "cascade", "cost"
    ]
    for h in range(1, 5)
]

# Remove rows without complete future observations
df = df.dropna(
    subset=future_columns
).reset_index(drop=True)

# ==================================================
# SEPARATE PREDICTION LABELS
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

# 0 means no upcoming cascade within four hours
df["future_cascade_timing"] = 0

for h in range(1, 5):

    mask = (
        currently_normal &
        (df["future_cascade_timing"] == 0) &
        (df[f"cascade_next_{h}h"] == 1)
    )

    df.loc[
        mask, "future_cascade_timing"
    ] = h

# ==================================================
# SCENARIO-BASED DATASET SPLITTING
# ==================================================

scenario_ids = sorted(
    df["scenario_id"].unique()
)

train_ids, remaining_ids = train_test_split(
    scenario_ids,
    test_size=0.30,
    random_state=42
)

val_ids, test_ids = train_test_split(
    remaining_ids,
    test_size=0.50,
    random_state=42
)

train = df[
    df["scenario_id"].isin(train_ids)
].copy()

validation = df[
    df["scenario_id"].isin(val_ids)
].copy()

test = df[
    df["scenario_id"].isin(test_ids)
].copy()

# Ensure no overlapping scenarios
assert not set(train_ids) & set(val_ids)
assert not set(train_ids) & set(test_ids)
assert not set(val_ids) & set(test_ids)

# ==================================================
# FEATURE SCALING
# ==================================================

scaler = StandardScaler()

scaled_columns = [
    f"{metric}_scaled"
    for metric in metrics
]

train[scaled_columns] = scaler.fit_transform(
    train[metrics]
)

validation[scaled_columns] = scaler.transform(
    validation[metrics]
)

test[scaled_columns] = scaler.transform(
    test[metrics]
)

# ==================================================
# SAVE PROCESSED DATASETS
# ==================================================

train.to_csv(
    "data/realistic_train.csv",
    index=False
)

validation.to_csv(
    "data/realistic_validation.csv",
    index=False
)

test.to_csv(
    "data/realistic_test.csv",
    index=False
)

joblib.dump(
    scaler,
    "data/realistic_scaler.pkl"
)

# ==================================================
# DISPLAY DATASET SUMMARY
# ==================================================

print("\nIMPROVED PREPROCESSING COMPLETED")
print("=" * 45)

print("Total processed records:", len(df))

print("\nTraining scenarios:", len(train_ids))
print("Validation scenarios:", len(val_ids))
print("Testing scenarios:", len(test_ids))

print("\nTraining records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))

# Inspect only development label distributions
for name, frame in [
    ("Training", train),
    ("Validation", validation)
]:

    normal = frame[
        frame["anomaly"] == 0
    ]

    print(f"\n{name} risk distribution")

    print(
        "Future root risks:",
        normal["future_root_risk"].sum()
    )

    print(
        "Future cascade risks:",
        normal["future_cascade_risk"].sum()
    )

    print(
        "Future anomaly risks:",
        normal["future_anomaly_risk"].sum()
    )

    print(
        "Cascade risk percentage:",
        round(
            normal["future_cascade_risk"].mean()
            * 100, 2
        ),
        "%"
    )

print("\nTest labels reserved for final evaluation.")
print("\nAll files saved successfully!")
