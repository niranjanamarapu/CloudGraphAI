
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load advanced dataset
df = pd.read_csv("data/advanced_cloud_metrics.csv")

print("Original dataset shape:", df.shape)

# Check data quality
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())

df = df.drop_duplicates()

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values")

# Sort observations in chronological order
df = df.sort_values(
    ["scenario_id", "service", "hour"]
).reset_index(drop=True)

# Group each service within each scenario
grouped = df.groupby(["scenario_id", "service"])

# Generate future prediction targets
for h in range(1, 5):

    df[f"anomaly_next_{h}h"] = (
        grouped["anomaly"].shift(-h)
    )

    df[f"cost_next_{h}h"] = (
        grouped["cost_usd"].shift(-h)
    )

# Remove rows without complete future observations
df = df.dropna().reset_index(drop=True)

# Will a currently normal service become abnormal
# within the next four hours?
future_columns = [
    "anomaly_next_1h",
    "anomaly_next_2h",
    "anomaly_next_3h",
    "anomaly_next_4h"
]

df["future_cascade_risk"] = (
    (df["anomaly"] == 0) &
    (df[future_columns].max(axis=1) == 1)
).astype(int)

# Split entire scenarios, not individual rows
scenario_ids = df["scenario_id"].unique()

train_ids, test_ids = train_test_split(
    scenario_ids,
    test_size=0.2,
    random_state=42
)

train_df = df[
    df["scenario_id"].isin(train_ids)
].copy()

test_df = df[
    df["scenario_id"].isin(test_ids)
].copy()

# Numerical input features
features = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

# Normalize numerical features
scaler = StandardScaler()

scaled_columns = [
    f"{feature}_scaled" for feature in features
]

# Learn scaling parameters only from training data
train_df[scaled_columns] = scaler.fit_transform(
    train_df[features]
)

test_df[scaled_columns] = scaler.transform(
    test_df[features]
)

# Save processed datasets
train_df.to_csv("data/train_data.csv", index=False)
test_df.to_csv("data/test_data.csv", index=False)

# Save scaler for future predictions
joblib.dump(scaler, "data/scaler.pkl")

print("\nPreprocessing completed successfully!")

print("Processed records:", len(df))
print("Training scenarios:", len(train_ids))
print("Testing scenarios:", len(test_ids))
print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("\nFuture risk distribution:")
print(df["future_cascade_risk"].value_counts())

print("\nFiles saved successfully!")
