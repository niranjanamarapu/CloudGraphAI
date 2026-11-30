
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

KEYS = ["scenario_id", "hour", "service"]

TARGET = "future_cascade_risk"

# ==================================================
# LOAD DATASETS
# ==================================================

raw = pd.read_csv(
    "data/realistic_cloud_metrics.csv",
    low_memory=False
)

train = pd.read_csv(
    "data/realistic_train_enhanced.csv",
    low_memory=False
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv",
    low_memory=False
)

test = pd.read_csv(
    "data/realistic_test_enhanced.csv",
    low_memory=False
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = config["features"]

print("Input features:", len(features))

# ==================================================
# VERIFY SCENARIO SEPARATION
# ==================================================

train_ids = set(train["scenario_id"])
val_ids = set(validation["scenario_id"])
test_ids = set(test["scenario_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

assert not raw.duplicated(KEYS).any()

# ==================================================
# GENERATE FAULT TIMING LABELS
# ==================================================

raw = raw.sort_values(
    ["scenario_id", "service", "hour"]
).reset_index(drop=True)

# A propagated fault is an anomaly
# that is not the original root fault.

raw["cascade_event"] = (
    (raw["anomaly"] == 1)
    & (raw["root_cause"] == 0)
).astype(int)

grouped = raw.groupby(
    ["scenario_id", "service"]
)

future_columns = []

for h in range(1, 5):

    column = f"cascade_next_{h}h"

    raw[column] = grouped[
        "cascade_event"
    ].shift(-h)

    future_columns.append(column)

# Remove incomplete future observations

raw = raw.dropna(
    subset=future_columns
).copy()

raw["fault_timing"] = 0

# Find earliest propagated fault
# within the next four hours.

for h in range(1, 5):

    mask = (
        (raw["anomaly"] == 0)
        & (raw["fault_timing"] == 0)
        & (raw[f"cascade_next_{h}h"] == 1)
    )

    raw.loc[mask, "fault_timing"] = h

timing_labels = raw[
    KEYS + ["fault_timing"]
].copy()

# ==================================================
# MERGE LABELS WITH ENHANCED DATASETS
# ==================================================

def prepare_dataset(frame, name):

    frame = frame.merge(
        timing_labels,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    if frame["fault_timing"].isna().any():

        raise ValueError(
            f"{name}: Missing timing labels."
        )

    frame["fault_timing"] = (
        frame["fault_timing"].astype(int)
    )

    # Ensure timing labels agree with
    # the existing cascade prediction target.

    mismatches = (
        (frame["fault_timing"] > 0).astype(int)
        != frame[TARGET].astype(int)
    ).sum()

    print(
        f"{name} label mismatches:",
        mismatches
    )

    if mismatches > 0:

        raise ValueError(
            "Timing labels do not match "
            "existing cascade labels. "
            "Check the simulator label definitions."
        )

    if not np.isfinite(
        frame[features].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"{name}: Invalid input features."
        )

    return frame


train = prepare_dataset(train, "Training")

validation = prepare_dataset(
    validation, "Validation"
)

test = prepare_dataset(test, "Testing")

# ==================================================
# SELECT CURRENTLY NORMAL SERVICES
# ==================================================

train_normal = train[
    train["anomaly"] == 0
].copy()

val_normal = validation[
    validation["anomaly"] == 0
].copy()

test_normal = test[
    test["anomaly"] == 0
].copy()

print("\nTRAINING TIMING DISTRIBUTION")

print(
    train_normal["fault_timing"]
    .value_counts()
    .sort_index()
)

# ==================================================
# TRAIN FAULT TIMING MODEL
# ==================================================

print("\nTRAINING FAULT TIMING MODEL V2...")

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(
    train_normal[features],
    train_normal["fault_timing"]
)

print("Training completed successfully.")

# ==================================================
# VALIDATION AND TEST PREDICTIONS
# ==================================================

val_predictions = model.predict(
    val_normal[features]
)

test_predictions = model.predict(
    test_normal[features]
)

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(name, actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    # Evaluate timing on actual cascade cases.

    risk_mask = actual > 0

    # Cases where the model also predicts a fault.

    detected_mask = (
        risk_mask & (predicted > 0)
    )

    exact_timing = (
        np.mean(
            actual[risk_mask]
            == predicted[risk_mask]
        )
        if risk_mask.any()
        else np.nan
    )

    within_one_hour = (
        np.mean(
            (predicted[risk_mask] > 0)
            & (
                np.abs(
                    actual[risk_mask]
                    - predicted[risk_mask]
                ) <= 1
            )
        )
        if risk_mask.any()
        else np.nan
    )

    timing_mae = (
        mean_absolute_error(
            actual[detected_mask],
            predicted[detected_mask]
        )
        if detected_mask.any()
        else np.nan
    )

    result = {
        "evaluation": name,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            labels=[0, 1, 2, 3, 4],
            average="macro",
            zero_division=0
        ),

        "cascade_precision": precision_score(
            actual > 0,
            predicted > 0,
            zero_division=0
        ),

        "cascade_recall": recall_score(
            actual > 0,
            predicted > 0,
            zero_division=0
        ),

        "cascade_f1": f1_score(
            actual > 0,
            predicted > 0,
            zero_division=0
        ),

        "exact_timing_accuracy": exact_timing,

        "within_one_hour_accuracy": within_one_hour,

        "detected_case_timing_mae": timing_mae,

        "actual_cascade_cases": int(
            risk_mask.sum()
        ),

        "detected_cascade_cases": int(
            detected_mask.sum()
        ),

        "missed_cascade_cases": int(
            (risk_mask & (predicted == 0)).sum()
        )
    }

    print("\n" + name.upper())
    print("=" * 50)

    for key, value in result.items():

        if key == "evaluation":
            continue

        if key.endswith("_mae"):

            print(
                f"{key}: {value:.3f} hours"
            )

        elif key.endswith("_cases"):

            print(f"{key}: {value}")

        else:

            print(
                f"{key}: {value * 100:.2f}%"
            )

    return result


val_results = evaluate(
    "Validation",
    val_normal["fault_timing"],
    val_predictions
)

test_results = evaluate(
    "Test",
    test_normal["fault_timing"],
    test_predictions
)

# ==================================================
# CLASSIFICATION REPORT
# ==================================================

labels = [0, 1, 2, 3, 4]

class_names = [
    "No Cascade",
    "1 Hour",
    "2 Hours",
    "3 Hours",
    "4 Hours"
]

print("\nTEST CLASSIFICATION REPORT")

print(
    classification_report(
        test_normal["fault_timing"],
        test_predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )
)

# ==================================================
# COMBINE TIMING MODEL WITH GNN
# ==================================================

# The GNN decides whether to issue a warning.
# The timing model estimates when it may happen.

all_predictions = test[KEYS].copy()

probabilities = model.predict_proba(
    test[features]
)

positive_indices = np.where(
    model.classes_ > 0
)[0]

if len(positive_indices) == 0:

    raise ValueError(
        "No positive timing classes learned."
    )

positive_classes = model.classes_[
    positive_indices
]

positive_scores = probabilities[
    :, positive_indices
]

all_predictions["estimated_fault_hour"] = (
    positive_classes[
        positive_scores.argmax(axis=1)
    ]
)

all_predictions["standalone_timing"] = (
    model.predict(test[features])
)

all_predictions["actual_fault_timing"] = (
    test["fault_timing"].to_numpy()
)

all_predictions["anomaly"] = (
    test["anomaly"].to_numpy()
)

gnn = pd.read_csv(
    "data/realistic_final_test_predictions.csv"
)

all_predictions = all_predictions.merge(
    gnn[KEYS + ["gnn_prediction"]],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert all_predictions[
    "gnn_prediction"
].notna().all()

all_predictions["combined_timing"] = np.where(
    all_predictions["gnn_prediction"] == 1,
    all_predictions["estimated_fault_hour"],
    0
)

combined_normal = all_predictions[
    all_predictions["anomaly"] == 0
]

combined_results = evaluate(
    "GNN + Timing Model Test",
    combined_normal["actual_fault_timing"],
    combined_normal["combined_timing"]
)

# ==================================================
# SAVE MODEL AND RESULTS
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "classes": model.classes_
    },
    "data/realistic_fault_timing_model.pkl"
)

summary = pd.DataFrame([
    val_results,
    test_results,
    combined_results
])

summary.to_csv(
    "data/realistic_fault_timing_summary.csv",
    index=False
)

all_predictions.to_csv(
    "data/realistic_fault_timing_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: FULL CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    test_normal["fault_timing"],
    test_predictions,
    labels=labels
)

fig, ax = plt.subplots(
    figsize=(9, 7)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=30
)

plt.title(
    "Fault Timing V2 - Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "data/realistic_fault_timing_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CASCADE-ONLY CONFUSION MATRIX
# ==================================================

risk_cases = combined_normal[
    combined_normal["actual_fault_timing"] > 0
]

cascade_cm = confusion_matrix(
    risk_cases["actual_fault_timing"],
    risk_cases["combined_timing"],
    labels=labels
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

im = ax.imshow(
    cascade_cm[1:, :],
    cmap="Blues"
)

ax.set_xticks(range(5))
ax.set_xticklabels(class_names, rotation=25)

ax.set_yticks(range(4))
ax.set_yticklabels(class_names[1:])

for i in range(4):

    for j in range(5):

        ax.text(
            j,
            i,
            cascade_cm[i + 1, j],
            ha="center",
            va="center",
            color=(
                "white"
                if cascade_cm[i + 1, j]
                > cascade_cm.max() / 2
                else "black"
            )
        )

plt.colorbar(im, ax=ax)

plt.xlabel("Predicted Fault Timing")
plt.ylabel("Actual Fault Timing")

plt.title(
    "GNN + Timing Model - Cascade Cases"
)

plt.tight_layout()

plt.savefig(
    "data/realistic_cascade_timing_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 3: TIMING PERFORMANCE
# ==================================================

comparison = pd.DataFrame([
    test_results,
    combined_results
]).set_index("evaluation")

metrics = [
    "exact_timing_accuracy",
    "within_one_hour_accuracy",
    "cascade_recall"
]

ax = (
    comparison[metrics] * 100
).T.plot(
    kind="bar",
    figsize=(11, 6)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f"
    )

plt.ylabel("Performance (%)")

plt.title(
    "Standalone vs GNN-Assisted Timing"
)

plt.xticks(
    range(3),
    [
        "Exact Timing",
        "Within 1 Hour",
        "Cascade Recall"
    ],
    rotation=0
)

plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_fault_timing_performance.png",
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
    "data/realistic_timing_feature_importance.csv",
    index=False
)

top = importance.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top["feature"],
    top["importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")

plt.title(
    "Fault Timing Prediction - Top 15 Features"
)

plt.tight_layout()

plt.savefig(
    "data/realistic_timing_feature_importance.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll models and results saved successfully.")

print(
    "\nFAULT TIMING VALIDATION COMPLETED!"
)

plt.show()
