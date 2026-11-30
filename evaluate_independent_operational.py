
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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

DATA = Path("experiments/independent_test")
MODELS = Path("experiments/v3_frozen")

KEYS = ["scenario_id", "hour", "service"]

print("Starting final operational evaluation...")

# ==================================================
# LOAD ALL SAVED PREDICTIONS
# ==================================================

test = pd.read_csv(
    DATA / "enhanced_test.csv",
    low_memory=False
)

detector = pd.read_csv(
    DATA / "detector_predictions.csv"
)

gnn = pd.read_csv(
    DATA / "gnn_independent_predictions.csv"
)

root = pd.read_csv(
    DATA / "root_cause_independent_predictions.csv"
)

snapshots = pd.read_csv(
    DATA / "root_cause_independent_snapshots.csv",
    keep_default_na=False
)

cost = pd.read_csv(
    DATA / "cost_independent_predictions.csv"
)

timing_previous = pd.read_csv(
    DATA / "timing_independent_predictions.csv"
)

print("All six prediction files loaded.")

# ==================================================
# VALIDATE DATASET KEYS
# ==================================================

for name, frame in [
    ("Test", test),
    ("Detector", detector),
    ("GNN", gnn),
    ("Root cause", root),
    ("Cost", cost)
]:

    if frame.duplicated(KEYS).any():
        raise ValueError(
            f"Duplicate keys in {name}"
        )

    if len(frame) != len(test):
        raise ValueError(
            f"Unexpected record count in {name}"
        )

    expected = pd.MultiIndex.from_frame(test[KEYS])
    observed = pd.MultiIndex.from_frame(frame[KEYS])

    if not expected.difference(observed).empty:
        raise ValueError(
            f"Missing observation keys in {name}"
        )

# ==================================================
# COMBINE MODEL OUTPUTS
# ==================================================

combined = test.copy()

combined = combined.merge(
    detector[
        KEYS + [
            "anomaly_score",
            "predicted_anomaly"
        ]
    ],
    on=KEYS,
    validate="one_to_one"
)

combined = combined.merge(
    gnn[
        KEYS + [
            "gnn_score",
            "gnn_prediction",
            "operational_warning"
        ]
    ],
    on=KEYS,
    validate="one_to_one"
)

combined = combined.merge(
    root[
        KEYS + [
            "root_score",
            "predicted_root"
        ]
    ],
    on=KEYS,
    validate="one_to_one"
)

cost_columns = [
    f"predicted_cost_{h}h"
    for h in range(1, 5)
]

combined = combined.merge(
    cost[KEYS + cost_columns],
    on=KEYS,
    validate="one_to_one"
)

assert len(combined) == len(test)

expected_warning = (
    (combined["gnn_prediction"] == 1)
    & (combined["predicted_anomaly"] == 0)
).astype(int)

assert np.array_equal(
    expected_warning,
    combined["operational_warning"]
), "Operational warning mismatch"

print("Model integration checks passed.")

# ==================================================
# LOAD FROZEN TIMING MODEL
# ==================================================

timing_config = joblib.load(
    MODELS / "fault_timing_v3_model.pkl"
)

timing_model = timing_config["model"]
timing_features = list(
    timing_config["features"]
)

method = timing_config["method"]

print("Timing method:", method)

if str(method).strip().lower() != "median hour":
    raise ValueError(
        f"Unexpected timing method: {method}"
    )

for feature in timing_features:

    if feature not in combined.columns:
        raise ValueError(
            f"Missing feature: {feature}"
        )

    if any(
        word in feature.lower()
        for word in [
            "future",
            "next_",
            "anomaly",
            "root_cause",
            "cascade_fault",
            "scenario_id"
        ]
    ):
        raise ValueError(
            f"Potential leakage: {feature}"
        )

assert np.isfinite(
    combined[timing_features].to_numpy(dtype=float)
).all()

# ==================================================
# MEDIAN-HOUR TIMING FUNCTION
# ==================================================

def predict_timing(frame):

    probabilities = timing_model.predict_proba(
        frame[timing_features]
    )

    classes = np.asarray(
        timing_model.classes_,
        dtype=int
    )

    order = np.argsort(classes)

    classes = classes[order]
    probabilities = probabilities[:, order]

    cumulative = np.cumsum(
        probabilities,
        axis=1
    )

    indices = np.argmax(
        cumulative >= 0.5,
        axis=1
    )

    return classes[indices]

# ==================================================
# VERIFY TIMING METHOD AGAINST PREVIOUS RESULTS
# ==================================================

previous = combined.merge(
    timing_previous[
        KEYS + ["predicted_timing"]
    ],
    on=KEYS,
    validate="one_to_one"
)

if len(previous) == 0:
    raise ValueError(
        "Previous timing predictions are missing"
    )

reproduced = predict_timing(previous)

agreement = np.mean(
    reproduced
    == previous["predicted_timing"].to_numpy()
)

print(
    f"Timing reproduction agreement: "
    f"{agreement * 100:.2f}%"
)

if agreement < 1.0:
    raise ValueError(
        "Timing method does not reproduce "
        "the previous predictions."
    )

# ==================================================
# OPERATIONAL TIMING PREDICTION
# ==================================================

# Select cases using model warnings only.
# No actual fault labels are used here.

warning_mask = (
    combined["operational_warning"] == 1
)

combined["operational_timing"] = 0

if warning_mask.any():

    combined.loc[
        warning_mask,
        "operational_timing"
    ] = predict_timing(
        combined.loc[warning_mask]
    )

# ==================================================
# ASSIGN OPERATIONAL STATUS
# ==================================================

combined["status"] = "No Warning"

combined.loc[
    warning_mask,
    "status"
] = "Future Cascade Risk"

combined.loc[
    combined["predicted_anomaly"] == 1,
    "status"
] = "Currently Abnormal"

# ==================================================
# CLASSIFICATION PERFORMANCE
# ==================================================

def classification_metrics(name, actual, predicted):

    return {
        "component": name,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual, predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual, predicted,
            zero_division=0
        ),

        "f1_score": f1_score(
            actual, predicted,
            zero_division=0
        )
    }


metrics = pd.DataFrame([

    classification_metrics(
        "Anomaly Detector",
        combined["anomaly"],
        combined["predicted_anomaly"]
    ),

    classification_metrics(
        "Operational Cascade Prediction",
        combined["future_cascade_risk"],
        combined["operational_warning"]
    )

])

print("\nOPERATIONAL CLASSIFICATION")
print("=" * 55)

print(metrics.to_string(index=False))

# ==================================================
# END-TO-END FAULT TIMING
# ==================================================

actual_risk = (
    combined["future_cascade_risk"] == 1
)

detected_risk = (
    actual_risk & warning_mask
)

actual_cases = combined.loc[actual_risk]

detected_cases = combined.loc[detected_risk]

actual_count = len(actual_cases)
detected_count = len(detected_cases)

missed_count = actual_count - detected_count

errors = np.abs(
    detected_cases["future_cascade_timing"]
    - detected_cases["operational_timing"]
)

exact_count = int((errors == 0).sum())

within_one_count = int((errors <= 1).sum())

timing_results = {

    "actual_cascade_cases": actual_count,

    "detected_cascade_cases": detected_count,

    "missed_cascade_cases": missed_count,

    "false_warnings": int(
        (warning_mask & ~actual_risk).sum()
    ),

    "exact_timing_accuracy": (
        exact_count / max(actual_count, 1)
    ),

    "within_one_hour_accuracy": (
        within_one_count / max(actual_count, 1)
    ),

    "detected_case_timing_mae": (
        errors.mean()
        if detected_count > 0
        else np.nan
    )
}

print("\nEND-TO-END FAULT TIMING")
print("=" * 55)

for name, value in timing_results.items():
    print(f"{name}: {value}")

# ==================================================
# ROOT CAUSE PERFORMANCE
# ==================================================

fault_snapshots = snapshots[
    snapshots["actual_root_count"] > 0
]

normal_snapshots = snapshots[
    snapshots["actual_root_count"] == 0
]

root_accuracy = (
    fault_snapshots["actual_root"]
    == fault_snapshots["predicted_root"]
).mean()

root_false_alarm = (
    normal_snapshots["predicted_root"] != "None"
).mean()

print("\nROOT CAUSE PERFORMANCE")
print("=" * 55)

print(
    f"Root cause accuracy: "
    f"{root_accuracy * 100:.2f}%"
)

print(
    f"No-root false alarm rate: "
    f"{root_false_alarm * 100:.2f}%"
)

# ==================================================
# COST FORECAST PERFORMANCE
# ==================================================

actual_cost_columns = [
    f"cost_next_{h}h"
    for h in range(1, 5)
]

actual_cost = combined[
    actual_cost_columns
].to_numpy(dtype=float)

predicted_cost = combined[
    cost_columns
].to_numpy(dtype=float)

baseline_cost = np.repeat(
    combined["cost_usd"]
    .to_numpy()
    .reshape(-1, 1),
    4,
    axis=1
)

cost_mae = mean_absolute_error(
    actual_cost.ravel(),
    predicted_cost.ravel()
)

baseline_mae = mean_absolute_error(
    actual_cost.ravel(),
    baseline_cost.ravel()
)

improvement = (
    (baseline_mae - cost_mae)
    / max(baseline_mae, 1e-10)
) * 100

print("\nCOST FORECAST PERFORMANCE")
print("=" * 55)

print(f"Model MAE: ${cost_mae:.4f}")
print(f"Baseline MAE: ${baseline_mae:.4f}")
print(f"MAE improvement: {improvement:.2f}%")

# ==================================================
# PREVENTIVE ACTION SIMULATION
# ==================================================

# Reuse training service baselines.
# Never calculate baselines from test observations.

feature_config = joblib.load(
    "data/realistic_feature_config.pkl"
)

normal_cost = feature_config["baselines"]["cost_usd"]

combined["reference_cost"] = (
    combined["service"].map(normal_cost)
)

assert combined["reference_cost"].notna().all()

# Only services with issued warnings are considered.

combined["four_hour_predicted_cost"] = (
    combined[cost_columns].sum(axis=1)
)

excess = np.maximum(
    predicted_cost
    - combined["reference_cost"]
      .to_numpy()
      .reshape(-1, 1),
    0
)

combined["potential_excess_cost"] = (
    excess.sum(axis=1)
    * warning_mask.astype(int)
)

# Recovery rates are hypothetical assumptions.

recovery_rates = [
    0.00, 0.25, 0.50, 0.75, 1.00
]

simulation_records = []

# Select one demonstration snapshot using
# predicted excess cost, not actual labels.

snapshot_excess = combined.groupby(
    ["scenario_id", "hour"]
)["potential_excess_cost"].sum()

demo_scenario, demo_hour = snapshot_excess.idxmax()

demo = combined[
    (combined["scenario_id"] == demo_scenario)
    & (combined["hour"] == demo_hour)
].copy()

without_action = demo[
    "four_hour_predicted_cost"
].sum()

for rate in recovery_rates:

    savings = (
        demo["potential_excess_cost"].sum()
        * rate
    )

    simulation_records.append({

        "scenario_id": demo_scenario,

        "hour": demo_hour,

        "assumed_recovery_rate": rate,

        "cost_without_action": without_action,

        "cost_with_action":
            without_action - savings,

        "simulated_savings": savings
    })

simulation = pd.DataFrame(
    simulation_records
)

print("\nPREVENTIVE ACTION SIMULATION")
print("=" * 55)

print("Demo scenario:", demo_scenario)
print("Demo hour:", demo_hour)

print(simulation.to_string(index=False))

print(
    "\nSavings are hypothetical, "
    "not measured cloud savings."
)

# ==================================================
# SAVE FINAL RESULTS
# ==================================================

combined.to_csv(
    DATA / "final_operational_predictions.csv",
    index=False
)

metrics.to_csv(
    DATA / "final_operational_metrics.csv",
    index=False
)

pd.DataFrame([timing_results]).to_csv(
    DATA / "final_operational_timing.csv",
    index=False
)

simulation.to_csv(
    DATA / "final_preventive_simulation.csv",
    index=False
)

summary = pd.DataFrame([{

    "independent_scenarios":
        combined["scenario_id"].nunique(),

    "independent_records": len(combined),

    "root_cause_accuracy": root_accuracy,

    "root_false_alarm_rate": root_false_alarm,

    "cost_mae": cost_mae,

    "baseline_cost_mae": baseline_mae,

    "cost_mae_improvement_percent": improvement,

    **timing_results
}])

summary.to_csv(
    DATA / "final_operational_summary.csv",
    index=False
)

# ==================================================
# GRAPH 1: CLASSIFICATION PERFORMANCE
# ==================================================

ax = metrics.set_index("component")[
    ["precision", "recall", "f1_score"]
].mul(100).plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f")

plt.ylabel("Performance (%)")
plt.ylim(0, 110)
plt.title("CloudGraph AI - Final Operational Performance")
plt.tight_layout()

plt.savefig(
    DATA / "final_operational_performance.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CASCADE CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    combined["future_cascade_risk"],
    combined["operational_warning"],
    labels=[0, 1]
)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Risk", "Cascade Risk"]
).plot(ax=ax, cmap="Blues")

plt.title("Final Operational Cascade Prediction")
plt.tight_layout()

plt.savefig(
    DATA / "final_operational_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 3: OPERATIONAL TIMING
# ==================================================

plt.figure(figsize=(9, 6))

bars = plt.bar(
    [
        "Cascade Recall",
        "Exact Timing",
        "Within 1 Hour"
    ],
    [
        detected_count / max(actual_count, 1) * 100,
        timing_results["exact_timing_accuracy"] * 100,
        timing_results["within_one_hour_accuracy"] * 100
    ]
)

plt.bar_label(bars, fmt="%.2f%%")
plt.ylim(0, 110)
plt.ylabel("Percentage of Actual Cascade Cases")
plt.title("End-to-End Fault Timing Performance")
plt.tight_layout()

plt.savefig(
    DATA / "final_operational_timing.png",
    dpi=300
)

# ==================================================
# GRAPH 4: PREVENTIVE ACTION SIMULATION
# ==================================================

plt.figure(figsize=(9, 6))

plt.plot(
    simulation["assumed_recovery_rate"] * 100,
    simulation["cost_without_action"],
    marker="o",
    label="Without Action"
)

plt.plot(
    simulation["assumed_recovery_rate"] * 100,
    simulation["cost_with_action"],
    marker="s",
    label="With Simulated Action"
)

plt.xlabel("Assumed Recovery Rate (%)")
plt.ylabel("Four-Hour Forecast Cost ($)")
plt.title("Preventive Action Sensitivity Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA / "final_preventive_simulation.png",
    dpi=300
)

# ==================================================
# COMPLETION
# ==================================================

print("\nAll final operational results saved.")
print("Models retrained: No")
print("Thresholds modified: No")
print("New scalers fitted: No")

print("\nFINAL OPERATIONAL EVALUATION COMPLETED!")

plt.show()
