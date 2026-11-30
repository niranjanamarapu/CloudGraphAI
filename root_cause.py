
import pandas as pd
import numpy as np
import networkx as nx

# Load datasets
train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

features = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

# Define cloud dependency graph
G = nx.DiGraph()

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

# Learn normal behaviour from training data
normal = train[train["anomaly"] == 0]

means = normal.groupby("service")[features].mean()
stds = normal.groupby("service")[features].std()

# Calculate anomaly severity
def calculate_severity(row):

    service = row["service"]

    z_scores = (
        row[features].astype(float) - means.loc[service]
    ) / stds.loc[service].clip(lower=0.0001)

    return float(z_scores.clip(lower=0).mean())


# Root cause identification
def identify_root_cause(scenario_id, hour):

    history = test[
        (test["scenario_id"] == scenario_id) &
        (test["hour"] <= hour)
    ].copy()

    history["severity"] = history.apply(
        calculate_severity,
        axis=1
    )

    current = history[
        history["hour"] == hour
    ].copy()

    # Detect currently abnormal services
    detected = current[
        current["severity"] >= 1.5
    ]

    if detected.empty:
        return pd.DataFrame()

    affected = set(detected["service"])

    scores = []

    for _, row in detected.iterrows():

        service = row["service"]

        # Find when the abnormality began
        service_history = history[
            history["service"] == service
        ].sort_values("hour", ascending=False)

        first_hour = hour

        for _, past in service_history.iterrows():

            if past["severity"] < 1.5:
                break

            first_hour = int(past["hour"])

        # Find affected downstream services
        downstream = nx.descendants(G, service)

        affected_downstream = len(
            downstream.intersection(affected)
        )

        # Combine severity, duration and graph impact
        score = (
            row["severity"] +
            0.5 * (hour - first_hour) +
            2 * affected_downstream
        )

        scores.append({
            "service": service,
            "severity": round(row["severity"], 2),
            "fault_start": first_hour,
            "affected_downstream": affected_downstream,
            "root_cause_score": round(score, 2)
        })

    return pd.DataFrame(scores).sort_values(
        "root_cause_score",
        ascending=False
    )


# Select an example with multiple affected services
# Ground truth is used only to select a demonstration
example = test.groupby(
    ["scenario_id", "hour"]
)["anomaly"].sum()

example = example[example >= 2]

if example.empty:

    print("No cascade example found.")

else:

    scenario_id, hour = example.index[0]

    results = identify_root_cause(
        scenario_id,
        hour
    )

    print("\n--- ROOT CAUSE ANALYSIS ---")

    print("Scenario ID:", scenario_id)
    print("Current hour:", hour)

    if results.empty:

        print("No abnormal services detected.")

    else:

        print("\nService Risk Ranking:")
        print(results.to_string(index=False))

        print(
            "\nProbable Root Cause:",
            results.iloc[0]["service"]
        )

        results.to_csv(
            "data/root_cause_results.csv",
            index=False
        )

    # Verify against simulation ground truth
    actual = test[
        (test["scenario_id"] == scenario_id) &
        (test["hour"] == hour) &
        (test["root_cause"] == 1)
    ]

    print(
        "\nActual Active Root Cause:",
        actual["service"].tolist()
    )
