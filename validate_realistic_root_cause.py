
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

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

test = test.sort_values(
    ["scenario_id", "hour", "service"]
)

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
].copy()

means = normal_train.groupby(
    "service"
)[FEATURES].mean()

stds = normal_train.groupby(
    "service"
)[FEATURES].std().clip(lower=0.000001)

# ==================================================
# CALCULATE ANOMALY SEVERITY
# ==================================================

def calculate_severity(row):

    service = row["service"]

    values = row[FEATURES].to_numpy(
        dtype=float
    )

    mean = means.loc[service].to_numpy()
    std = stds.loc[service].to_numpy()

    z_scores = (values - mean) / std

    positive_z = np.maximum(
        z_scores, 0
    )

    return float(positive_z.mean())


test["severity"] = test.apply(
    calculate_severity,
    axis=1
)

test["detected_anomaly"] = (
    test["severity"] >= THRESHOLD
).astype(int)

# ==================================================
# ROOT CAUSE VALIDATION
# ==================================================

results = []

total_normal_snapshots = 0
false_alarm_snapshots = 0
ambiguous_snapshots = 0

print("\nVALIDATING ROOT CAUSE IDENTIFICATION")
print("=" * 50)

for scenario, scenario_data in test.groupby(
    "scenario_id"
):

    onset = {}

    for hour, current in scenario_data.groupby(
        "hour"
    ):

        # Only detected abnormalities are used
        # to generate root cause predictions.

        affected = current[
            current["detected_anomaly"] == 1
        ]

        affected_services = set(
            affected["service"]
        )

        # Track continuous abnormal behaviour

        for service in SERVICES:

            if service in affected_services:

                if service not in onset:
                    onset[service] = hour

            else:
                onset.pop(service, None)

        # Rank potential root causes

        ranking = []

        for _, row in affected.iterrows():

            service = row["service"]

            descendants = nx.descendants(
                G, service
            )

            affected_downstream = len(
                descendants & affected_services
            )

            abnormal_duration = (
                hour - onset[service]
            )

            score = (
                row["severity"]
                + 0.5 * abnormal_duration
                + 2.0 * affected_downstream
            )

            ranking.append({
                "service": service,
                "score": score
            })

        ranking = sorted(
            ranking,
            key=lambda item: item["score"],
            reverse=True
        )

        predicted_root = (
            ranking[0]["service"]
            if ranking else "None"
        )

        top_two = [
            item["service"]
            for item in ranking[:2]
        ]

        # Ground truth is used ONLY for evaluation.

        actual_roots = current[
            (current["root_cause"] == 1)
            & (current["anomaly"] == 1)
        ]["service"].tolist()

        if current["anomaly"].sum() == 0:

            total_normal_snapshots += 1

            if predicted_root != "None":
                false_alarm_snapshots += 1

        # Evaluate snapshots with one active root.

        if len(actual_roots) != 1:

            if current["anomaly"].sum() > 0:
                ambiguous_snapshots += 1

            continue

        actual_root = actual_roots[0]

        results.append({
            "scenario_id": scenario,
            "hour": hour,
            "actual_root": actual_root,
            "predicted_root": predicted_root,
            "top1_correct": int(
                predicted_root == actual_root
            ),
            "top2_correct": int(
                actual_root in top_two
            ),
            "affected_services": len(
                affected_services
            )
        })

# ==================================================
# PERFORMANCE METRICS
# ==================================================

results_df = pd.DataFrame(results)

if results_df.empty:

    raise ValueError(
        "No eligible root cause snapshots found."
    )

top1_accuracy = results_df[
    "top1_correct"
].mean()

top2_accuracy = results_df[
    "top2_correct"
].mean()

missed_detection = (
    results_df["predicted_root"] == "None"
).sum()

false_alarm_rate = (
    false_alarm_snapshots
    / max(total_normal_snapshots, 1)
)

print("\nROOT CAUSE VALIDATION RESULTS")
print("=" * 50)

print(
    "Test scenarios:",
    test["scenario_id"].nunique()
)

print(
    "Evaluated fault snapshots:",
    len(results_df)
)

print(
    f"Top-1 accuracy: "
    f"{top1_accuracy * 100:.2f}%"
)

print(
    f"Top-2 accuracy: "
    f"{top2_accuracy * 100:.2f}%"
)

print(
    "Missed detections:",
    missed_detection
)

print(
    f"Normal snapshot false alarm rate: "
    f"{false_alarm_rate * 100:.2f}%"
)

print(
    "Excluded ambiguous fault snapshots:",
    ambiguous_snapshots
)

# ==================================================
# SERVICE-WISE PERFORMANCE
# ==================================================

service_results = results_df.groupby(
    "actual_root"
).agg(
    total_cases=("top1_correct", "size"),
    correct_predictions=("top1_correct", "sum"),
    accuracy=("top1_correct", "mean")
).reset_index()

service_results["accuracy"] *= 100

print("\nSERVICE-WISE ROOT CAUSE ACCURACY")

print(
    service_results.round(2).to_string(
        index=False
    )
)

# ==================================================
# SAVE RESULTS
# ==================================================

results_df.to_csv(
    "data/realistic_root_cause_predictions.csv",
    index=False
)

service_results.to_csv(
    "data/realistic_root_cause_service_results.csv",
    index=False
)

summary = pd.DataFrame([{
    "evaluated_snapshots": len(results_df),
    "top1_accuracy": top1_accuracy,
    "top2_accuracy": top2_accuracy,
    "missed_detections": missed_detection,
    "normal_false_alarm_rate": false_alarm_rate,
    "excluded_fault_snapshots": ambiguous_snapshots,
    "severity_threshold": THRESHOLD
}])

summary.to_csv(
    "data/realistic_root_cause_summary.csv",
    index=False
)

# ==================================================
# GRAPH 1: ROOT CAUSE ACCURACY
# ==================================================

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Top-1 Accuracy", "Top-2 Accuracy"],
    [
        top1_accuracy * 100,
        top2_accuracy * 100
    ],
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("Root Cause Identification Performance")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_root_cause_accuracy.png",
    dpi=300
)

# ==================================================
# GRAPH 2: SERVICE-WISE ACCURACY
# ==================================================

plt.figure(figsize=(10, 5))

bars = plt.bar(
    service_results["actual_root"],
    service_results["accuracy"]
)

plt.bar_label(bars, fmt="%.1f%%")

plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")
plt.title("Service-wise Root Cause Accuracy")
plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    "data/realistic_root_cause_service_accuracy.png",
    dpi=300
)

# ==================================================
# GRAPH 3: CONFUSION MATRIX
# ==================================================

labels = SERVICES + ["None"]

cm = confusion_matrix(
    results_df["actual_root"],
    results_df["predicted_root"],
    labels=labels
)

fig, ax = plt.subplots(
    figsize=(10, 8)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Root Cause Identification Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "data/realistic_root_cause_confusion_matrix.png",
    dpi=300
)

print("\nAll results saved successfully!")

print(
    "\nROOT CAUSE VALIDATION COMPLETED!"
)

plt.show()
