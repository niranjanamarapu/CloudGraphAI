import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve
)

# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = "experiments/v3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

KEYS = ["scenario_id", "hour", "service"]

SERVICES = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

TARGET = "root_cause"

# ==================================================
# LOAD DATASETS
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv",
    low_memory=False
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv",
    low_memory=False
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = list(config["features"])

print("Input features:", len(features))
print("Training records:", len(train))
print("Validation records:", len(validation))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

assert set(train["scenario_id"]).isdisjoint(
    set(validation["scenario_id"])
)

assert not train.duplicated(KEYS).any()
assert not validation.duplicated(KEYS).any()

for feature in features:

    forbidden = [
        "anomaly",
        "root_cause",
        "future",
        "next_",
        "fault_timing",
        "cascade_event",
        "scenario_id"
    ]

    if any(
        word in feature.lower()
        for word in forbidden
    ):

        raise ValueError(
            f"Potential label leakage: {feature}"
        )

for frame in [train, validation]:

    assert TARGET in frame.columns

    assert set(
        frame[TARGET].unique()
    ).issubset({0, 1})

    assert np.isfinite(
        frame[features].to_numpy(dtype=float)
    ).all()

    assert (
        frame.groupby(
            ["scenario_id", "hour"]
        )["service"].nunique() == 5
    ).all()

# ==================================================
# PREPARE TRAINING DATA
# ==================================================

X_train = train[features]
y_train = train[TARGET].astype(int)

X_val = validation[features]
y_val = validation[TARGET].astype(int)

print("\nROOT CAUSE CLASS DISTRIBUTION")
print(y_train.value_counts())

# ==================================================
# TRAIN ROOT CAUSE CLASSIFIER
# ==================================================

print("\nTRAINING ROOT CAUSE V3...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=18,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed successfully.")

# ==================================================
# ROOT CAUSE SCORES
# ==================================================

scores = model.predict_proba(X_val)[:, 1]

results = validation[KEYS].copy()

results["actual_root"] = y_val.to_numpy()

results["root_score"] = scores

# ==================================================
# LOAD ANOMALY DETECTOR V3
# ==================================================

anomaly_config = joblib.load(
    f"{OUTPUT_DIR}/anomaly_detector_v3.pkl"
)

anomaly_model = anomaly_config["model"]

anomaly_features = anomaly_config["features"]

anomaly_threshold = anomaly_config["threshold"]

anomaly_scores = anomaly_model.predict_proba(
    validation[anomaly_features]
)[:, 1]

results["anomaly_score"] = anomaly_scores

results["detected_anomaly"] = (
    anomaly_scores >= anomaly_threshold
).astype(int)

# ==================================================
# ROOT CAUSE THRESHOLD OPTIMIZATION
# ==================================================

# Evaluate whether each service is an active
# original fault, rather than a propagated fault.

precision, recall, thresholds = (
    precision_recall_curve(y_val, scores)
)

threshold_df = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision[:-1],
    "recall": recall[:-1]
})

threshold_df["f1_score"] = (
    2
    * threshold_df["precision"]
    * threshold_df["recall"]
    / np.maximum(
        threshold_df["precision"]
        + threshold_df["recall"],
        1e-10
    )
)

best = threshold_df.sort_values(
    ["f1_score", "precision"],
    ascending=False
).iloc[0]

best_threshold = float(best["threshold"])

print(
    "\nSelected root cause threshold:",
    round(best_threshold, 4)
)

results["predicted_root"] = (
    results["root_score"] >= best_threshold
).astype(int)

# ==================================================
# SERVICE-LEVEL CLASSIFICATION METRICS
# ==================================================

service_precision = precision_score(
    results["actual_root"],
    results["predicted_root"],
    zero_division=0
)

service_recall = recall_score(
    results["actual_root"],
    results["predicted_root"],
    zero_division=0
)

service_f1 = f1_score(
    results["actual_root"],
    results["predicted_root"],
    zero_division=0
)

service_ap = average_precision_score(
    results["actual_root"],
    results["root_score"]
)

print("\nROOT CAUSE CLASSIFICATION")
print("=" * 50)

print(f"Precision: {service_precision * 100:.2f}%")
print(f"Recall: {service_recall * 100:.2f}%")
print(f"F1-score: {service_f1 * 100:.2f}%")
print(f"Average precision: {service_ap * 100:.2f}%")

# ==================================================
# SNAPSHOT-LEVEL ROOT CAUSE RANKING
# ==================================================

snapshot_records = []

for (scenario, hour), group in results.groupby(
    ["scenario_id", "hour"]
):

    # Ranking uses model scores only.

    ranked = group.sort_values(
        "root_score",
        ascending=False
    )

    candidates = ranked[
        ranked["root_score"] >= best_threshold
    ]

    if candidates.empty:

        predicted_root = "None"
        top_two = []

    else:

        predicted_root = candidates.iloc[0]["service"]

        top_two = candidates.head(2)["service"].tolist()

    # Ground truth is used only for evaluation.

    actual_roots = group.loc[
        group["actual_root"] == 1,
        "service"
    ].tolist()

    actual_set = set(actual_roots)

    if actual_roots:

        top1_correct = (
            predicted_root in actual_set
        )

        top2_correct = bool(
            actual_set.intersection(top_two)
        )

    else:

        top1_correct = (
            predicted_root == "None"
        )

        top2_correct = top1_correct

    snapshot_records.append({

        "scenario_id": scenario,

        "hour": hour,

        "actual_root": (
            "|".join(actual_roots)
            if actual_roots else "None"
        ),

        "actual_root_count": len(actual_roots),

        "predicted_root": predicted_root,

        "second_candidate": (
            top_two[1]
            if len(top_two) > 1 else "None"
        ),

        "top1_correct": int(top1_correct),

        "top2_correct": int(top2_correct),

        "root_score": float(
            ranked.iloc[0]["root_score"]
        )
    })

snapshots = pd.DataFrame(snapshot_records)

# ==================================================
# EVALUATE ACTIVE ROOT CAUSE SNAPSHOTS
# ==================================================

fault_cases = snapshots[
    snapshots["actual_root_count"] > 0
].copy()

no_root_cases = snapshots[
    snapshots["actual_root_count"] == 0
].copy()

assert not fault_cases.empty

top1_accuracy = fault_cases[
    "top1_correct"
].mean()

top2_accuracy = fault_cases[
    "top2_correct"
].mean()

overall_accuracy = snapshots[
    "top1_correct"
].mean()

no_root_false_alarm_rate = (
    no_root_cases["predicted_root"] != "None"
).mean()

print("\nROOT CAUSE RANKING PERFORMANCE")
print("=" * 50)

print("Total snapshots:", len(snapshots))

print("Active root snapshots:", len(fault_cases))

print("No active root snapshots:", len(no_root_cases))

print(f"Top-1 accuracy: {top1_accuracy * 100:.2f}%")

print(f"Top-2 accuracy: {top2_accuracy * 100:.2f}%")

print(
    f"Overall snapshot accuracy: "
    f"{overall_accuracy * 100:.2f}%"
)

print(
    f"No-root false alarm rate: "
    f"{no_root_false_alarm_rate * 100:.2f}%"
)

# ==================================================
# SERVICE-WISE ROOT CAUSE PERFORMANCE
# ==================================================

service_records = []

for service in SERVICES:

    cases = fault_cases[
        fault_cases["actual_root"].apply(
            lambda value: service in value.split("|")
        )
    ]

    if cases.empty:
        continue

    correct = int(
        (cases["predicted_root"] == service).sum()
    )

    service_records.append({

        "service": service,

        "total_cases": len(cases),

        "correct_predictions": correct,

        "accuracy": correct / len(cases)
    })

service_results = pd.DataFrame(service_records)

print("\nSERVICE-WISE ROOT CAUSE ACCURACY")

print(service_results.to_string(index=False))

# ==================================================
# SAVE MODEL AND RESULTS
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": best_threshold,
        "services": SERVICES
    },
    f"{OUTPUT_DIR}/root_cause_v3_model.pkl"
)

summary = pd.DataFrame([{

    "evaluation": "validation",

    "precision": service_precision,

    "recall": service_recall,

    "f1_score": service_f1,

    "average_precision": service_ap,

    "top1_accuracy": top1_accuracy,

    "top2_accuracy": top2_accuracy,

    "overall_snapshot_accuracy": overall_accuracy,

    "no_root_false_alarm_rate": no_root_false_alarm_rate,

    "active_root_snapshots": len(fault_cases)
}])

summary.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_results.csv",
    index=False
)

service_results.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_service_results.csv",
    index=False
)

snapshots.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_snapshots.csv",
    index=False
)

results.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_predictions.csv",
    index=False
)

threshold_df.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_thresholds.csv",
    index=False
)

# ==================================================
# GRAPH 1: ROOT CAUSE ACCURACY
# ==================================================

plt.figure(figsize=(8, 6))

values = [
    top1_accuracy * 100,
    top2_accuracy * 100
]

bars = plt.bar(
    ["Top-1 Accuracy", "Top-2 Accuracy"],
    values,
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f%%")

plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)

plt.title(
    "Root Cause V3 - Validation Performance"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_v3_accuracy.png",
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

plt.ylabel("Accuracy (%)")
plt.ylim(0, 110)

plt.title(
    "Root Cause V3 - Service-wise Accuracy"
)

plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_v3_services.png",
    dpi=300
)

# ==================================================
# GRAPH 3: CONFUSION MATRIX
# ==================================================

# Use snapshots with zero or one active root
# for a conventional multiclass confusion matrix.

single_root_cases = snapshots[
    snapshots["actual_root_count"] <= 1
]

labels = SERVICES + ["None"]

cm = confusion_matrix(
    single_root_cases["actual_root"],
    single_root_cases["predicted_root"],
    labels=labels
)

fig, ax = plt.subplots(figsize=(10, 8))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

ax.set_title(
    "Root Cause V3 - Validation Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_v3_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 4: FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({

    "feature": features,

    "importance": model.feature_importances_

}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    f"{OUTPUT_DIR}/root_cause_v3_importance.csv",
    index=False
)

top = importance.head(15)

plt.figure(figsize=(11, 7))

plt.barh(
    top["feature"],
    top["importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")

plt.title(
    "Root Cause V3 - Top 15 Features"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_v3_importance.png",
    dpi=300
)

# ==================================================
# GRAPH 5: THRESHOLD OPTIMIZATION
# ==================================================

plt.figure(figsize=(10, 6))

for metric in [
    "precision",
    "recall",
    "f1_score"
]:

    plt.plot(
        threshold_df["threshold"],
        threshold_df[metric],
        label=metric
    )

plt.axvline(
    best_threshold,
    color="red",
    linestyle="--",
    label="Selected threshold"
)

plt.xlabel("Root Cause Threshold")
plt.ylabel("Score")

plt.title(
    "Root Cause V3 - Threshold Optimization"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/root_cause_v3_threshold.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll Root Cause V3 results saved.")

print("Output folder:", OUTPUT_DIR)

print("Original V2 models remain unchanged.")

print("Test dataset has not been accessed.")

print("\nROOT CAUSE V3 TRAINING COMPLETED!")

plt.show()