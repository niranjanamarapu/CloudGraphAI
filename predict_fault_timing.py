
import pandas as pd
import numpy as np
import networkx as nx
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# Load datasets
train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

raw = pd.read_csv("data/advanced_cloud_metrics.csv")

features = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

# Cloud dependency graph
G = nx.DiGraph()

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

# Create fault timing labels
def prepare_data(df):

    df = df.copy()

    lookup = raw.set_index(
        ["scenario_id", "service", "hour"]
    )["anomaly"]

    future = []

    for h in range(1, 5):

        keys = pd.MultiIndex.from_arrays([
            df["scenario_id"],
            df["service"],
            df["hour"] + h
        ])

        future.append(
            lookup.reindex(keys).to_numpy()
        )

    future = np.column_stack(future)

    # 0 = no fault within four hours
    # 1 to 4 = first future fault hour
    df["fault_timing"] = 0

    for h in range(4, 0, -1):

        df.loc[
            future[:, h - 1] == 1,
            "fault_timing"
        ] = h

    # Exclude incomplete future observations
    df = df.loc[
        ~np.isnan(future).any(axis=1)
    ].copy()

    # Add connected service metrics
    for feature in features:

        df[f"neighbour_{feature}"] = 0.0

    for service in G.nodes():

        ancestors = list(
            nx.ancestors(G, service)
        )

        if not ancestors:
            continue

        mask = df["service"] == service

        connected = df[
            df["service"].isin(ancestors)
        ]

        aggregated = connected.groupby(
            ["scenario_id", "hour"]
        )[features].max()

        keys = pd.MultiIndex.from_frame(
            df.loc[mask, ["scenario_id", "hour"]]
        )

        values = aggregated.reindex(keys)

        for feature in features:

            df.loc[
                mask, f"neighbour_{feature}"
            ] = values[feature].to_numpy()

    # Encode service names
    df = pd.get_dummies(
        df,
        columns=["service"],
        dtype=int
    )

    return df


train_data = prepare_data(train)
test_data = prepare_data(test)

# Only predict currently normal services
train_data = train_data[
    train_data["anomaly"] == 0
].copy()

test_data = test_data[
    test_data["anomaly"] == 0
].copy()

# Model inputs
input_columns = features + [
    f"neighbour_{f}" for f in features
]

input_columns += [
    col for col in train_data.columns
    if col.startswith("service_")
]

X_train = train_data[input_columns]

X_test = test_data.reindex(
    columns=input_columns,
    fill_value=0
)

y_train = train_data["fault_timing"]
y_test = test_data["fault_timing"]

# Train fault timing model
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training fault timing model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n--- FAULT TIMING RESULTS ---")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2, 3, 4],
    target_names=[
        "No Future Fault",
        "Fault in 1 Hour",
        "Fault in 2 Hours",
        "Fault in 3 Hours",
        "Fault in 4 Hours"
    ],
    zero_division=0
))

print("\nConfusion Matrix:")

print(confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1, 2, 3, 4]
))

# Save model
joblib.dump({
    "model": model,
    "features": input_columns
}, "data/fault_timing_model.pkl")

# Save predictions
output = test.loc[
    test_data.index,
    ["scenario_id", "hour", "service"]
].copy()

output["actual_fault_timing"] = (
    y_test.to_numpy()
)

output["predicted_fault_timing"] = (
    predictions
)

output.to_csv(
    "data/fault_timing_predictions.csv",
    index=False
)

# Display predicted upcoming faults
warnings = output[
    output["predicted_fault_timing"] > 0
]

print("\n--- PREDICTED UPCOMING FAULTS ---")

print(warnings.head(15).to_string(index=False))

print("\nFault timing prediction completed!")
