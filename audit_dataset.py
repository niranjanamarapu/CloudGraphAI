
import pandas as pd

# Load original dataset
df = pd.read_csv(
    "data/advanced_cloud_metrics.csv"
)

test = pd.read_csv("data/test_data.csv")

df = df.sort_values(
    ["scenario_id", "service", "hour"]
).reset_index(drop=True)

# Identify propagated faults
df["cascade_fault"] = (
    (df["anomaly"] == 1) &
    (df["root_cause"] == 0)
).astype(int)

grouped = df.groupby(
    ["scenario_id", "service"]
)

# Generate separate future targets
for h in range(1, 5):

    df[f"root_next_{h}h"] = (
        grouped["root_cause"].shift(-h)
    )

    df[f"cascade_next_{h}h"] = (
        grouped["cascade_fault"].shift(-h)
    )

root_columns = [
    f"root_next_{h}h"
    for h in range(1, 5)
]

cascade_columns = [
    f"cascade_next_{h}h"
    for h in range(1, 5)
]

df = df.dropna(
    subset=root_columns + cascade_columns
).copy()

# Consider currently normal services
df = df[df["anomaly"] == 0].copy()

df["future_root_risk"] = (
    df[root_columns].max(axis=1) == 1
).astype(int)

df["future_true_cascade_risk"] = (
    df[cascade_columns].max(axis=1) == 1
).astype(int)

# Audit only the original test scenarios
audit = df.merge(
    test[[
        "scenario_id",
        "service",
        "hour",
        "future_cascade_risk"
    ]],
    on=["scenario_id", "service", "hour"],
    how="inner",
    validate="one_to_one"
)

root = audit["future_root_risk"] == 1
cascade = audit["future_true_cascade_risk"] == 1
old_risk = audit["future_cascade_risk"] == 1

print("\nDATASET AND LABEL AUDIT")
print("=" * 45)

print("Total test samples:", len(audit))

print(
    "Original future-risk samples:",
    old_risk.sum()
)

print(
    "Upcoming root faults only:",
    (root & ~cascade).sum()
)

print(
    "Upcoming cascade faults only:",
    (cascade & ~root).sum()
)

print(
    "Both types:",
    (root & cascade).sum()
)

print(
    "No upcoming faults:",
    (~root & ~cascade).sum()
)

print(
    "\nTrue cascade risk percentage:",
    round(cascade.mean() * 100, 2),
    "%"
)

# Check whether the old label combines both
combined = root | cascade

mismatches = (
    old_risk != combined
).sum()

print(
    "Original label mismatches:",
    mismatches
)

print("\nSERVICE-WISE RISK DISTRIBUTION")

distribution = audit.groupby("service")[
    [
        "future_cascade_risk",
        "future_root_risk",
        "future_true_cascade_risk"
    ]
].sum()

print(distribution)

# Save audit without changing existing datasets
audit.to_csv(
    "data/dataset_audit.csv",
    index=False
)

distribution.to_csv(
    "data/service_risk_audit.csv"
)

print("\nDataset audit completed successfully.")
