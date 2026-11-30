
import pandas as pd
import numpy as np
import networkx as nx
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load datasets
train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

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

# Add connected service information
def prepare_features(df):

    df = df.copy()

    for feature in features:

        df[f"upstream_{feature}"] = 0.0
        df[f"ancestor_{feature}"] = 0.0

    for service in G.nodes():

        parents = list(G.predecessors(service))
        ancestors = list(nx.ancestors(G, service))

        mask = df["service"] == service

        keys = pd.MultiIndex.from_frame(
            df.loc[mask, ["scenario_id", "hour"]]
        )

        for nodes, prefix in [
            (parents, "upstream"),
            (ancestors, "ancestor")
        ]:

            if not nodes:
                continue

            neighbour_data = df[
                df["service"].isin(nodes)
            ]

            aggregated = neighbour_data.groupby(
                ["scenario_id", "hour"]
            )[features].max()

            values = aggregated.reindex(keys)

            for feature in features:

                df.loc[
                    mask, f"{prefix}_{feature}"
                ] = values[feature].to_numpy()

    df = pd.get_dummies(
        df,
        columns=["service"],
        dtype=int
    )

    return df


train_features = prepare_features(train)
test_features = prepare_features(test)

input_columns = features.copy()

input_columns += [
    f"upstream_{f}" for f in features
]

input_columns += [
    f"ancestor_{f}" for f in features
]

input_columns += [
    col for col in train_features.columns
    if col.startswith("service_")
]

X_train = train_features[input_columns]
X_test = test_features[input_columns]

# Predict costs for the next four hours
targets = [
    "cost_next_1h",
    "cost_next_2h",
    "cost_next_3h",
    "cost_next_4h"
]

y_train = train_features[targets]
y_test = test_features[targets]

print("Training future cost prediction model...")

# Multi-output regression model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Generate future cost predictions
predictions = model.predict(X_test)

print("\n--- COST PREDICTION RESULTS ---")

evaluation = []

for i in range(4):

    actual = y_test.iloc[:, i]
    predicted = predictions[:, i]

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    evaluation.append({
        "horizon": i + 1,
        "mae": mae,
        "rmse": rmse,
        "r2_score": r2
    })

    print(f"\nPrediction after {i + 1} hour(s)")
    print(f"MAE: ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")

# Save model
joblib.dump({
    "model": model,
    "features": input_columns
}, "data/cost_prediction_model.pkl")

# Save evaluation results
pd.DataFrame(evaluation).to_csv(
    "data/cost_prediction_results.csv",
    index=False
)

# Store predictions
output = test[
    ["scenario_id", "hour", "service", "cost_usd"]
].copy()

for i in range(4):

    output[f"predicted_cost_{i + 1}h"] = (
        predictions[:, i]
    )

    output[f"actual_cost_{i + 1}h"] = (
        y_test.iloc[:, i].to_numpy()
    )

output.to_csv(
    "data/future_cost_predictions.csv",
    index=False
)

# Select an example with an active root fault
example = test[test["root_cause"] == 1]

if not example.empty:

    scenario = example.iloc[0]["scenario_id"]
    hour = example.iloc[0]["hour"]

    selected = output[
        (output["scenario_id"] == scenario) &
        (output["hour"] == hour)
    ]

    print("\n--- FUTURE COST FORECAST ---")
    print("Scenario:", scenario)
    print("Current hour:", hour)

    columns = [
        "service",
        "cost_usd",
        "predicted_cost_1h",
        "predicted_cost_2h",
        "predicted_cost_3h",
        "predicted_cost_4h"
    ]

    print(
        selected[columns]
        .round(2)
        .to_string(index=False)
    )

    current_cost = selected["cost_usd"].sum()

    future_costs = [
        selected[f"predicted_cost_{i}h"].sum()
        for i in range(1, 5)
    ]

    print(f"\nCurrent total cost: ${current_cost:.2f}")

    print(
        f"Predicted cost after 4 hours: "
        f"${future_costs[-1]:.2f}"
    )

    print(
        f"Predicted hourly cost change: "
        f"${future_costs[-1] - current_cost:.2f}"
    )

    # Plot future infrastructure costs
    plt.figure(figsize=(9, 5))

    plt.plot(
        [0, 1, 2, 3, 4],
        [current_cost] + future_costs,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Hours from current time")
    plt.ylabel("Total hourly cloud cost ($)")
    plt.title("CloudGraph AI - Future Cost Forecast")
    plt.xticks([0, 1, 2, 3, 4])
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "data/future_cost_forecast.png",
        dpi=200
    )

    plt.show()

print("\nCost prediction completed successfully!")
