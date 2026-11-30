
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import networkx as nx

from torch_geometric.nn import GCNConv

# Load existing datasets and predictions
train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

cost_predictions = pd.read_csv(
    "data/future_cost_predictions.csv"
)

timing_predictions = pd.read_csv(
    "data/fault_timing_predictions.csv"
)

# Load trained GNN
checkpoint = torch.load(
    "data/gnn_model.pth",
    map_location="cpu"
)

services = checkpoint["services"]
features = checkpoint["features"]
threshold = checkpoint["threshold"]

# Cloud dependency graph
G = nx.DiGraph()

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

edge_index = torch.tensor([
    [2, 3, 4, 1],
    [1, 1, 1, 0]
], dtype=torch.long)


# GNN architecture
class CloudGNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(4, 32)
        self.conv2 = GCNConv(32, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, x, edge_index):

        x = torch.relu(
            self.conv1(x, edge_index)
        )

        x = torch.relu(
            self.conv2(x, edge_index)
        )

        return self.output(x).squeeze(-1)


model = CloudGNN()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# Learn normal service behaviour
raw_features = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

normal = train[train["anomaly"] == 0]

means = normal.groupby("service")[
    raw_features
].mean()

stds = normal.groupby("service")[
    raw_features
].std().clip(lower=0.0001)

normal_cost = normal.groupby(
    "service"
)["cost_usd"].mean()


# Calculate anomaly severity
def severity(row):

    service = row["service"]

    z = (
        row[raw_features].astype(float)
        - means.loc[service]
    ) / stds.loc[service]

    return float(z.clip(lower=0).mean())


# Recommendations
recommendations = {
    "Database": "Investigate slow queries and retry loops.",
    "Application_Server": "Investigate CPU load and retries.",
    "API_Gateway": "Investigate excessive requests.",
    "Cache": "Investigate cache misses and memory pressure.",
    "Storage": "Investigate repeated reads and writes."
}


# Integrated cloud analysis
def analyze_cloud(scenario, hour, recovery_rate=0.8):

    if not 0 <= recovery_rate <= 1:
        raise ValueError("Recovery rate must be between 0 and 1.")

    history = test[
        (test["scenario_id"] == scenario) &
        (test["hour"] <= hour)
    ].copy()

    current = history[
        history["hour"] == hour
    ].copy()

    if set(current["service"]) != set(services):
        raise ValueError("Incomplete cloud snapshot.")

    history["severity"] = history.apply(
        severity, axis=1
    )

    current["severity"] = current.apply(
        severity, axis=1
    )

    current = current.set_index(
        "service"
    ).loc[services].reset_index()

    # Detect currently abnormal services
    current["detected_anomaly"] = (
        current["severity"] >= 1.5
    )

    abnormal = set(
        current.loc[
            current["detected_anomaly"],
            "service"
        ]
    )

    # Identify probable root cause
    scores = {}

    for service in abnormal:

        service_history = history[
            history["service"] == service
        ].sort_values("hour", ascending=False)

        first_hour = hour

        for _, past in service_history.iterrows():

            if past["severity"] < 1.5:
                break

            first_hour = int(past["hour"])

        downstream = nx.descendants(G, service)

        affected_count = len(
            downstream.intersection(abnormal)
        )

        current_severity = current.loc[
            current["service"] == service,
            "severity"
        ].iloc[0]

        scores[service] = (
            current_severity
            + 0.5 * (hour - first_hour)
            + 2 * affected_count
        )

    root = max(scores, key=scores.get) if scores else None

    # GNN future-risk prediction
    x = torch.tensor(
        current[features].values,
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = model(x, edge_index)

        probabilities = torch.sigmoid(
            logits
        ).numpy()

    current["risk_score"] = probabilities

    current["future_risk"] = (
        (current["risk_score"] >= threshold) &
        (~current["detected_anomaly"])
    )

    # Select matching cost predictions
    costs = cost_predictions[
        (cost_predictions["scenario_id"] == scenario) &
        (cost_predictions["hour"] == hour)
    ].copy()

    cost_columns = [
        f"predicted_cost_{h}h"
        for h in range(1, 5)
    ]

    current = current.merge(
        costs[["service"] + cost_columns],
        on="service",
        how="left"
    )

    if current[cost_columns].isna().any().any():
        raise ValueError("Missing cost predictions.")

    # Select matching fault timing predictions
    timing = timing_predictions[
        (timing_predictions["scenario_id"] == scenario) &
        (timing_predictions["hour"] == hour)
    ]

    current = current.merge(
        timing[
            ["service", "predicted_fault_timing"]
        ],
        on="service",
        how="left"
    )

    # Determine service status
    def get_status(row):

        if row["detected_anomaly"]:
            return "Currently Abnormal"

        if row["future_risk"]:
            return "Future Risk"

        return "Normal"

    current["status"] = current.apply(
        get_status, axis=1
    )

    # Estimated fault timing
    def get_timing(row):

        if row["detected_anomaly"]:
            return "Already affected"

        if not row["future_risk"]:
            return "No GNN warning"

        h = row["predicted_fault_timing"]

        if pd.isna(h) or h == 0:
            return "Timing uncertain"

        return f"In {int(h)} hour(s)"

    current["expected_fault"] = current.apply(
        get_timing, axis=1
    )

    # Preventive action simulation
    affected = set()

    if root is not None:
        affected = nx.descendants(G, root)
        affected.add(root)

    current["potential_savings"] = 0.0

    for h in range(1, 5):

        predicted = f"predicted_cost_{h}h"
        corrected = f"cost_with_action_{h}h"

        current[corrected] = current[predicted]

        for index, row in current.iterrows():

            service = row["service"]

            if service not in affected:
                continue

            excess = max(
                row[predicted]
                - normal_cost.loc[service],
                0
            )

            savings = excess * recovery_rate

            current.loc[index, corrected] -= savings

            current.loc[
                index, "potential_savings"
            ] += savings

    total_without = current[
        cost_columns
    ].sum().sum()

    total_with = current[
        [
            f"cost_with_action_{h}h"
            for h in range(1, 5)
        ]
    ].sum().sum()

    summary = {
        "scenario_id": scenario,
        "hour": hour,
        "root_cause": root or "None detected",
        "current_hourly_cost": current["cost_usd"].sum(),
        "four_hour_cost_without_action": total_without,
        "four_hour_cost_with_action": total_with,
        "potential_savings": total_without - total_with,
        "recovery_rate": recovery_rate,
        "recommendation": recommendations.get(
            root, "Continue monitoring."
        )
    }

    return current, summary


# Run demonstration
if __name__ == "__main__":

    # Use our previous root cause example
    scenario = 16
    hour = 4

    results, summary = analyze_cloud(
        scenario,
        hour
    )

    print("\n--- CLOUDGRAPH AI ---")

    print("Scenario:", scenario)
    print("Current hour:", hour)

    print(
        "Probable root cause:",
        summary["root_cause"]
    )

    columns = [
        "service",
        "status",
        "risk_score",
        "expected_fault",
        "cost_usd",
        "predicted_cost_4h",
        "potential_savings"
    ]

    print("\n--- SERVICE ANALYSIS ---")

    print(
        results[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\n--- FINANCIAL IMPACT ---")

    print(
        f"Cost without action: "
        f"${summary['four_hour_cost_without_action']:.2f}"
    )

    print(
        f"Cost with action: "
        f"${summary['four_hour_cost_with_action']:.2f}"
    )

    print(
        f"Potential savings: "
        f"${summary['potential_savings']:.2f}"
    )

    print(
        "\nRecommendation:",
        summary["recommendation"]
    )

    results.to_csv(
        "data/integrated_predictions.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        "data/integrated_summary.csv",
        index=False
    )

    print("\nModel integration completed successfully!")

