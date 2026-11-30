
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error
)

# ==================================================
# CONFIGURATION
# ==================================================

KEYS = ["scenario_id", "hour", "service"]

FEATURES = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

SERVICES = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

THRESHOLD = 1.5
RECOVERY_RATE = 0.8

# ==================================================
# LOAD DATASETS
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/realistic_test_enhanced.csv",
    low_memory=False
)

gnn = pd.read_csv(
    "data/realistic_final_test_predictions.csv"
)

cost = pd.read_csv(
    "data/realistic_cost_predictions.csv"
)

timing = pd.read_csv(
    "data/realistic_fault_timing_predictions.csv"
)

print("All datasets loaded successfully.")

# ==================================================
# CLOUD DEPENDENCY GRAPH
# ==================================================

G = nx.DiGraph()

G.add_nodes_from(SERVICES)

G.add_edges_from([
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
])

# ==================================================
# LEARN NORMAL SERVICE BEHAVIOUR
# ==================================================

normal_train = train[
    train["anomaly"] == 0
]

means = normal_train.groupby(
    "service"
)[FEATURES].mean()

stds = normal_train.groupby(
    "service"
)[FEATURES].std().clip(lower=0.000001)

normal_costs = normal_train.groupby(
    "service"
)["cost_usd"].mean()

# ==================================================
# KEEP GROUND TRUTH SEPARATE
# ==================================================

truth = test[
    KEYS + [
        "anomaly",
        "root_cause",
        "future_cascade_risk"
    ]
].copy()

truth = truth.merge(
    timing[
        KEYS + ["actual_fault_timing"]
    ],
    on=KEYS,
    validate="one_to_one"
)

# Only observed metrics and model outputs
# are used for operational decisions.

operational = test[
    KEYS + FEATURES
].copy()

# ==================================================
# MERGE SAVED MODEL OUTPUTS
# ==================================================

operational = operational.merge(
    gnn[
        KEYS + [
            "gnn_score",
            "gnn_prediction"
        ]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

cost_columns = [
    f"predicted_cost_{h}h"
    for h in range(1, 5)
]

operational = operational.merge(
    cost[KEYS + cost_columns],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

operational = operational.merge(
    timing[
        KEYS + ["estimated_fault_hour"]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert len(operational) == len(test)

assert operational.notna().all().all()

operational = operational.sort_values(
    ["scenario_id", "hour", "service"]
).reset_index(drop=True)

# ==================================================
# CURRENT ANOMALY DETECTION
# ==================================================

def calculate_severity(row):

    service = row["service"]

    values = row[FEATURES].to_numpy(
        dtype=float
    )

    mean = means.loc[service].to_numpy()
    std = stds.loc[service].to_numpy()

    z_scores = (values - mean) / std

    return float(
        np.maximum(z_scores, 0).mean()
    )


operational["severity"] = operational.apply(
    calculate_severity,
    axis=1
)

operational["detected_anomaly"] = (
    operational["severity"] >= THRESHOLD
).astype(int)

# ==================================================
# OPERATIONAL CASCADE WARNINGS
# ==================================================

# Suppress future warnings only when the
# service is DETECTED as currently abnormal.
# Actual anomaly labels are not used.

operational["operational_warning"] = (
    (operational["detected_anomaly"] == 0)
    &
    (operational["gnn_prediction"] == 1)
).astype(int)

operational["status"] = np.select(
    [
        operational["detected_anomaly"] == 1,
        operational["operational_warning"] == 1
    ],
    [
        "Currently Abnormal",
        "Future Risk"
    ],
    default="No Warning"
)

# ==================================================
# FAULT TIMING ESTIMATION
# ==================================================

operational["operational_timing"] = np.where(
    operational["operational_warning"] == 1,
    operational["estimated_fault_hour"],
    0
)

# ==================================================
# PREVENTIVE RECOMMENDATIONS
# ==================================================

recommendations = {
    "Database":
        "Investigate slow queries and retry loops.",

    "Application_Server":
        "Inspect application workload and resource usage.",

    "API_Gateway":
        "Inspect request spikes and rate limiting.",

    "Cache":
        "Investigate cache misses and eviction rates.",

    "Storage":
        "Inspect storage latency and I/O bottlenecks.",

    "None":
        "Continue monitoring cloud services."
}

# ==================================================
# ROOT CAUSE AND COST SIMULATION
# ==================================================

service_results = []
snapshot_results = []

print("\nRUNNING OPERATIONAL SIMULATION...")

for scenario, scenario_data in operational.groupby(
    "scenario_id"
):

    onset = {}

    for hour, current in scenario_data.groupby(
        "hour"
    ):

        current = current.copy()

        affected = current[
            current["detected_anomaly"] == 1
        ]

        affected_services = set(
            affected["service"]
        )

        # Track abnormal behaviour over time.

        for service in SERVICES:

            if service in affected_services:

                if service not in onset:
                    onset[service] = hour

            else:
                onset.pop(service, None)

        ranking = []

        for _, row in affected.iterrows():

            service = row["service"]

            descendants = nx.descendants(
                G, service
            )

            downstream = len(
                descendants & affected_services
            )

            duration = hour - onset[service]

            score = (
                row["severity"]
                + 0.5 * duration
                + 2.0 * downstream
            )

            ranking.append(
                (service, score)
            )

        ranking.sort(
            key=lambda item: item[1],
            reverse=True
        )

        root = (
            ranking[0][0]
            if ranking else "None"
        )

        current["predicted_root"] = root

        # Services potentially affected by root.

        intervention_services = set()

        if root != "None":

            intervention_services = (
                nx.descendants(G, root)
                | {root}
            )

        # Simulate reducing excess predicted cost.

        for h in range(1, 5):

            predicted_column = (
                f"predicted_cost_{h}h"
            )

            action_column = (
                f"cost_with_action_{h}h"
            )

            current[action_column] = (
                current[predicted_column]
            )

            for idx, row in current.iterrows():

                service = row["service"]

                if service not in intervention_services:
                    continue

                predicted = row[predicted_column]

                normal = normal_costs.loc[service]

                excess = max(
                    predicted - normal, 0
                )

                savings = excess * RECOVERY_RATE

                current.loc[
                    idx, action_column
                ] = max(predicted - savings, 0)

        action_columns = [
            f"cost_with_action_{h}h"
            for h in range(1, 5)
        ]

        current["four_hour_cost_without_action"] = (
            current[cost_columns].sum(axis=1)
        )

        current["four_hour_cost_with_action"] = (
            current[action_columns].sum(axis=1)
        )

        current["potential_savings"] = (
            current["four_hour_cost_without_action"]
            - current["four_hour_cost_with_action"]
        )

        without_action = current[
            "four_hour_cost_without_action"
        ].sum()

        with_action = current[
            "four_hour_cost_with_action"
        ].sum()

        snapshot_results.append({
            "scenario_id": scenario,
            "hour": hour,
            "predicted_root": root,

            "detected_anomalies": int(
                current["detected_anomaly"].sum()
            ),

            "future_warnings": int(
                current["operational_warning"].sum()
            ),

            "current_hourly_cost":
                current["cost_usd"].sum(),

            "four_hour_cost_without_action":
                without_action,

            "four_hour_cost_with_action":
                with_action,

            "potential_savings":
                without_action - with_action,

            "recommendation":
                recommendations[root]
        })

        service_results.append(current)

operational_results = pd.concat(
    service_results,
    ignore_index=True
)

snapshots = pd.DataFrame(
    snapshot_results
)

# ==================================================
# EVALUATION: ACCESS GROUND TRUTH ONLY NOW
# ==================================================

evaluation = operational_results.merge(
    truth,
    on=KEYS,
    validate="one_to_one"
)

# ==================================================
# CLASSIFICATION METRICS
# ==================================================

def evaluate(name, actual, predicted):

    result = {
        "component": name,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "f1_score": f1_score(
            actual,
            predicted,
            zero_division=0
        )
    }

    print("\n" + name.upper())
    print("=" * 45)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:

        print(
            f"{metric}: "
            f"{result[metric] * 100:.2f}%"
        )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )
    )

    return result


anomaly_results = evaluate(
    "Current Anomaly Detection",
    evaluation["anomaly"],
    evaluation["detected_anomaly"]
)

cascade_results = evaluate(
    "Operational Cascade Prediction",
    evaluation["future_cascade_risk"],
    evaluation["operational_warning"]
)

# Compare on the same actually normal samples
# used in our earlier GNN evaluation.

normal_evaluation = evaluation[
    evaluation["anomaly"] == 0
]

normal_cascade_results = evaluate(
    "Operational Cascade - Normal Subset",
    normal_evaluation["future_cascade_risk"],
    normal_evaluation["operational_warning"]
)

# ==================================================
# ROOT CAUSE EVALUATION
# ==================================================

root_correct = []
normal_snapshot_count = 0
false_root_alarms = 0

for _, current in evaluation.groupby(
    ["scenario_id", "hour"]
):

    actual_roots = current[
        (current["root_cause"] == 1)
        &
        (current["anomaly"] == 1)
    ]["service"].tolist()

    predicted_root = current[
        "predicted_root"
    ].iloc[0]

    if len(actual_roots) == 1:

        root_correct.append(
            int(predicted_root == actual_roots[0])
        )

    if current["anomaly"].sum() == 0:

        normal_snapshot_count += 1

        if predicted_root != "None":
            false_root_alarms += 1

root_accuracy = (
    np.mean(root_correct)
    if root_correct else np.nan
)

false_alarm_rate = (
    false_root_alarms
    / max(normal_snapshot_count, 1)
)

print("\nROOT CAUSE PERFORMANCE")
print("=" * 45)

print(
    f"Root cause accuracy: "
    f"{root_accuracy * 100:.2f}%"
)

print(
    "Evaluated snapshots:",
    len(root_correct)
)

print(
    f"Normal snapshot false alarm rate: "
    f"{false_alarm_rate * 100:.2f}%"
)

# ==================================================
# OPERATIONAL FAULT TIMING EVALUATION
# ==================================================

risk_cases = evaluation[
    evaluation["actual_fault_timing"] > 0
]

detected_cases = risk_cases[
    risk_cases["operational_timing"] > 0
]

exact_timing = (
    (
        risk_cases["actual_fault_timing"]
        == risk_cases["operational_timing"]
    ).mean()
)

within_one_hour = (
    (
        (risk_cases["operational_timing"] > 0)
        &
        (
            abs(
                risk_cases["actual_fault_timing"]
                - risk_cases["operational_timing"]
            ) <= 1
        )
    ).mean()
)

timing_mae = (
    mean_absolute_error(
        detected_cases["actual_fault_timing"],
        detected_cases["operational_timing"]
    )
    if not detected_cases.empty
    else np.nan
)

print("\nOPERATIONAL FAULT TIMING")
print("=" * 45)

print(
    f"Exact timing accuracy: "
    f"{exact_timing * 100:.2f}%"
)

print(
    f"Within one hour: "
    f"{within_one_hour * 100:.2f}%"
)

print(
    f"Detected-case timing MAE: "
    f"{timing_mae:.3f} hours"
)

# ==================================================
# OPERATIONAL COST FORECAST EVALUATION
# ==================================================

actual_cost_columns = [
    f"actual_cost_{h}h"
    for h in range(1, 5)
]

cost_evaluation = operational_results.merge(
    cost[KEYS + actual_cost_columns],
    on=KEYS,
    validate="one_to_one"
)

cost_mae = mean_absolute_error(
    cost_evaluation[actual_cost_columns].to_numpy(),
    cost_evaluation[cost_columns].to_numpy()
)

print("\nOPERATIONAL COST FORECAST")
print("=" * 45)

print(
    f"Hourly service cost MAE: "
    f"${cost_mae:.4f}"
)

# ==================================================
# SAVE OPERATIONAL RESULTS
# ==================================================

metrics = pd.DataFrame([
    anomaly_results,
    cascade_results,
    normal_cascade_results
])

metrics.to_csv(
    "data/operational_classification_results.csv",
    index=False
)

operational_results.to_csv(
    "data/operational_service_results.csv",
    index=False
)

snapshots.to_csv(
    "data/operational_snapshot_results.csv",
    index=False
)

summary = pd.DataFrame([{
    "test_scenarios":
        test["scenario_id"].nunique(),

    "test_observations":
        len(test),

    "root_cause_accuracy":
        root_accuracy,

    "normal_snapshot_false_alarm_rate":
        false_alarm_rate,

    "exact_timing_accuracy":
        exact_timing,

    "within_one_hour_accuracy":
        within_one_hour,

    "timing_mae":
        timing_mae,

    "cost_mae":
        cost_mae,

    "recovery_rate":
        RECOVERY_RATE
}])

summary.to_csv(
    "data/operational_summary.csv",
    index=False
)

# ==================================================
# GRAPH 1: OPERATIONAL PERFORMANCE
# ==================================================

comparison = metrics.set_index(
    "component"
)[[
    "precision",
    "recall",
    "f1_score"
]] * 100

ax = comparison.T.plot(
    kind="bar",
    figsize=(11, 6)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        fontsize=8
    )

plt.title(
    "CloudGraph AI - Operational Performance"
)

plt.ylabel("Performance (%)")
plt.xticks(rotation=0)
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/operational_performance.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, actual, predicted, title in [
    (
        axes[0],
        evaluation["anomaly"],
        evaluation["detected_anomaly"],
        "Current Anomaly Detection"
    ),
    (
        axes[1],
        evaluation["future_cascade_risk"],
        evaluation["operational_warning"],
        "Operational Cascade Prediction"
    )
]:

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Negative",
            "Positive"
        ]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(title)

plt.tight_layout()

plt.savefig(
    "data/operational_confusion_matrices.png",
    dpi=300
)

# ==================================================
# GRAPH 3: ORIGINAL VS OPERATIONAL GNN
# ==================================================

original = pd.read_csv(
    "data/realistic_final_test_results.csv"
)

original_gnn = original[
    original["model"] == "GNN V2"
].iloc[0]

comparison = pd.DataFrame({
    "Original GNN": [
        original_gnn["precision"],
        original_gnn["recall"],
        original_gnn["f1_score"]
    ],

    "Operational GNN": [
        normal_cascade_results["precision"],
        normal_cascade_results["recall"],
        normal_cascade_results["f1_score"]
    ]

}, index=[
    "Precision",
    "Recall",
    "F1-score"
]) * 100

ax = comparison.plot(
    kind="bar",
    figsize=(9, 5)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f"
    )

plt.title(
    "Ground-Truth Filtering vs Operational Detection"
)

plt.ylabel("Performance (%)")
plt.xticks(rotation=0)
plt.ylim(0, 110)
plt.tight_layout()

plt.savefig(
    "data/operational_gnn_comparison.png",
    dpi=300
)

# ==================================================
# GRAPH 4: PREVENTIVE ACTION EXAMPLE
# ==================================================

examples = snapshots[
    (snapshots["predicted_root"] != "None")
    &
    (snapshots["future_warnings"] > 0)
]

if not examples.empty:

    example = examples.iloc[0]

    scenario = example["scenario_id"]
    hour = example["hour"]

    current = operational_results[
        (
            operational_results["scenario_id"]
            == scenario
        )
        &
        (
            operational_results["hour"]
            == hour
        )
    ]

    without_action = [
        current[f"predicted_cost_{h}h"].sum()
        for h in range(1, 5)
    ]

    with_action = [
        current[f"cost_with_action_{h}h"].sum()
        for h in range(1, 5)
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, 5),
        without_action,
        marker="o",
        label="Without Action"
    )

    plt.plot(
        range(1, 5),
        with_action,
        marker="s",
        label="With Simulated Action"
    )

    plt.xticks(range(1, 5))

    plt.xlabel("Future Hour")
    plt.ylabel("Cloud Cost ($)")

    plt.title(
        f"Preventive Action Simulation - "
        f"Scenario {scenario}, Hour {hour}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        "data/operational_preventive_action.png",
        dpi=300
    )

    print("\nPREVENTIVE ACTION EXAMPLE")
    print("=" * 45)

    print("Scenario:", scenario)
    print("Hour:", hour)

    print(
        "Probable root:",
        example["predicted_root"]
    )

    print(
        f"Cost without action: "
        f"${sum(without_action):.2f}"
    )

    print(
        f"Cost with simulated action: "
        f"${sum(with_action):.2f}"
    )

    print(
        f"Potential savings: "
        f"${example['potential_savings']:.2f}"
    )

    print(
        "Recommendation:",
        example["recommendation"]
    )

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nTest scenarios:", test["scenario_id"].nunique())

print("Test observations:", len(test))

print("Evaluated snapshots:", len(snapshots))

print("\nAll operational results saved successfully.")

print("\nOPERATIONAL SYSTEM TESTING COMPLETED!")

plt.show()
