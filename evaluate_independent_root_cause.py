import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_DIR = "experiments/v3_frozen"
OUTPUT_DIR = "experiments/independent_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

KEYS = ["scenario_id", "hour", "service"]

# ==================================================
# LOAD DATASET AND FROZEN MODEL
# ==================================================

test = pd.read_csv(
    f"{OUTPUT_DIR}/enhanced_test.csv",
    low_memory=False
)

config = joblib.load(
    f"{MODEL_DIR}/root_cause_v3_model.pkl"
)

model = config["model"]
features = list(config["features"])
threshold = float(config["threshold"])
services = list(config["services"])

print("Frozen root cause model loaded.")
print("Model:", type(model).__name__)
print("Threshold:", threshold)
print("Input features:", len(features))
print("Independent records:", len(test))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

assert not test.duplicated(KEYS).any()

for feature in features:

    forbidden = [
        "future",
        "next_",
        "anomaly",
        "root_cause",
        "cascade_fault",
        "fault_timing",
        "scenario_id"
    ]

    if any(
        word in feature.lower()
        for word in forbidden
    ):
        raise ValueError(
            f"Potential leakage: {feature}"
        )

    if feature not in test.columns:
        raise ValueError(
            f"Missing feature: {feature}"
        )

assert np.isfinite(
    test[features].to_numpy(dtype=float)
).all()

print("Data safety checks passed.")

# ==================================================
# ROOT CAUSE PREDICTION
# ==================================================

positive_index = list(
    model.classes_
).index(1)

scores = model.predict_proba(
    test[features]
)[:, positive_index]

predictions = test[
    KEYS + ["root_cause", "anomaly"]
].copy()

predictions["root_score"] = scores

predictions["predicted_root"] = (
    scores >= threshold
).astype(int)

# ==================================================
# SNAPSHOT-LEVEL ROOT CAUSE IDENTIFICATION
# ==================================================

records = []

for (scenario, hour), group in predictions.groupby(
    ["scenario_id", "hour"]
):

    ranked = group.sort_values(
        "root_score",
        ascending=False
    )

    candidates = ranked[
        ranked["root_score"] >= threshold
    ]

    predicted_root = "None"
    second_root = "None"

    if len(candidates) >= 1:

        predicted_root = candidates.iloc[0]["service"]

    if len(candidates) >= 2:

        second_root = candidates.iloc[1]["service"]

    # Ground truth used only for evaluation

    actual_roots = group.loc[
        group["root_cause"] == 1,
        "service"
    ].tolist()

    actual_root = (
        actual_roots[0]
        if len(actual_roots) == 1
        else "None"
    )

    records.append({

        "scenario_id": scenario,

        "hour": hour,

        "actual_root": actual_root,

        "actual_root_count": len(actual_roots),

        "actual_roots": "|".join(actual_roots),

        "predicted_root": predicted_root,

        "second_root": second_root,

        "highest_root_score":
            ranked.iloc[0]["root_score"],

        "top1_correct":
            predicted_root in actual_roots,

        "top2_correct":
            predicted_root in actual_roots
            or second_root in actual_roots
    })

snapshots = pd.DataFrame(records)

# ==================================================
# PERFORMANCE EVALUATION
# ==================================================

fault_cases = snapshots[
    snapshots["actual_root_count"] > 0
]

normal_cases = snapshots[
    snapshots["actual_root_count"] == 0
]

single_root_cases = snapshots[
    snapshots["actual_root_count"] == 1
]

multi_root_cases = snapshots[
    snapshots["actual_root_count"] > 1
]

top1 = fault_cases["top1_correct"].mean()

top2 = fault_cases["top2_correct"].mean()

false_alarm = (
    normal_cases["predicted_root"] != "None"
).mean()

print("\nINDEPENDENT ROOT CAUSE RESULTS")
print("=" * 50)

print("Total snapshots:", len(snapshots))
print("Fault snapshots:", len(fault_cases))
print("No-root snapshots:", len(normal_cases))
print("Multiple-root snapshots:", len(multi_root_cases))

print(f"\nTop-1 accuracy: {top1 * 100:.2f}%")
print(f"Top-2 accuracy: {top2 * 100:.2f}%")

print(
    f"No-root false alarm rate: "
    f"{false_alarm * 100:.2f}%"
)

# ==================================================
# SERVICE-WISE ACCURACY
# ==================================================

service_records = []

for service in services:

    subset = single_root_cases[
        single_root_cases["actual_root"] == service
    ]

    correct = (
        subset["predicted_root"] == service
    ).sum()

    accuracy = (
        correct / len(subset)
        if len(subset) > 0
        else np.nan
    )

    service_records.append({

        "service": service,

        "total_cases": len(subset),

        "correct_predictions": correct,

        "accuracy": accuracy
    })

service_results = pd.DataFrame(
    service_records
)

print("\nSERVICE-WISE ROOT CAUSE ACCURACY")
print(service_results.to_string(index=False))

# ==================================================
# SAVE RESULTS
# ==================================================

summary = pd.DataFrame([{

    "model": "Root Cause V3",

    "evaluation": "independent_test",

    "top1_accuracy": top1,

    "top2_accuracy": top2,

    "no_root_false_alarm_rate": false_alarm,

    "fault_snapshots": len(fault_cases),

    "normal_snapshots": len(normal_cases),

    "multiple_root_snapshots": len(multi_root_cases)
}])

predictions.to_csv(
    f"{OUTPUT_DIR}/root_cause_independent_predictions.csv",
    index=False
)

snapshots.to_csv(
    f"{OUTPUT_DIR}/root_cause_independent_snapshots.csv",
    index=False
)

summary.to_csv(
    f"{OUTPUT_DIR}/root_cause_independent_results.csv",
    index=False
)

service_results.to_csv(
    f"{OUTPUT_DIR}/root_cause_independent_services.csv",
    index=False
)

# ==================================================
# GRAPH 1: ROOT CAUSE PERFORMANCE
# ==================================================

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Top-1 Accuracy", "Top-2 Accuracy"],
    [top1 * 100, top2 * 100],
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")

plt.title(
    "Independent Root Cause Identification"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_independent_accuracy.png",
    dpi=300
)

# ==================================================
# GRAPH 2: SERVICE-WISE ACCURACY
# ==================================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    service_results["service"],
    service_results["accuracy"] * 100
)

plt.bar_label(bars, fmt="%.1f%%")

plt.xticks(rotation=20)
plt.ylim(0, 110)
plt.ylabel("Accuracy (%)")

plt.title(
    "Independent Service-wise Root Cause Accuracy"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_independent_services.png",
    dpi=300
)

# ==================================================
# GRAPH 3: CONFUSION MATRIX
# ==================================================

# Exclude multiple-root snapshots from the
# single-label confusion matrix.

cm_cases = snapshots[
    snapshots["actual_root_count"] <= 1
]

labels = services + ["None"]

cm = confusion_matrix(
    cm_cases["actual_root"],
    cm_cases["predicted_root"],
    labels=labels
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title(
    "Independent Root Cause Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_independent_confusion.png",
    dpi=300
)

print("\nAll independent root cause results saved.")
print("Models retrained: No")
print("Thresholds modified: No")

print("\nINDEPENDENT ROOT CAUSE EVALUATION COMPLETED!")

plt.show()