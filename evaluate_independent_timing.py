import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    mean_absolute_error
)

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_DIR = "experiments/v3_frozen"
OUTPUT_DIR = "experiments/independent_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# LOAD INDEPENDENT DATASET
# ==================================================

test = pd.read_csv(
    f"{OUTPUT_DIR}/enhanced_test.csv",
    low_memory=False
)

# ==================================================
# LOAD FROZEN TIMING MODEL
# ==================================================

config = joblib.load(
    f"{MODEL_DIR}/fault_timing_v3_model.pkl"
)

model = config["model"]
features = list(config["features"])
method = config["method"]

print("Frozen timing model loaded.")
print("Model:", type(model).__name__)
print("Prediction method:", method)
print("Input features:", len(features))
print("Independent records:", len(test))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

KEYS = ["scenario_id", "hour", "service"]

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
            f"Potential label leakage: {feature}"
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
# GENERATE TIMING PREDICTIONS
# ==================================================

probabilities = model.predict_proba(
    test[features]
)

classes = np.asarray(
    model.classes_
)

assert np.array_equal(
    classes, [1, 2, 3, 4]
)

# Apply the previously selected prediction method

if method.lower() == "median hour":

    cumulative = np.cumsum(
        probabilities,
        axis=1
    )

    predicted = classes[
        np.argmax(
            cumulative >= 0.5,
            axis=1
        )
    ]

elif method.lower() == "most likely hour":

    predicted = classes[
        np.argmax(
            probabilities,
            axis=1
        )
    ]

else:

    raise ValueError(
        f"Unknown prediction method: {method}"
    )

# ==================================================
# CONDITIONAL TIMING EVALUATION
# ==================================================

# Ground truth is used only for evaluation.
# Evaluate timing on actual future cascade cases.

mask = (
    (test["anomaly"] == 0) &
    (test["future_cascade_risk"] == 1)
).to_numpy()

actual = test.loc[
    mask,
    "future_cascade_timing"
].to_numpy(dtype=int)

predicted_cases = predicted[mask]

assert len(actual) > 0

assert np.isin(
    actual, [1, 2, 3, 4]
).all()

print("\nActual cascade-risk cases:", len(actual))

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def calculate_metrics(name, y_true, y_pred):

    errors = np.abs(
        y_true - y_pred
    )

    return {

        "model": name,

        "exact_timing_accuracy":
            np.mean(errors == 0),

        "within_one_hour_accuracy":
            np.mean(errors <= 1),

        "timing_mae":
            mean_absolute_error(
                y_true,
                y_pred
            ),

        "evaluated_cases":
            len(y_true)
    }

# ==================================================
# FIXED TIMING BASELINES
# ==================================================

records = []

for hour in [1, 2, 3, 4]:

    baseline = np.full(
        len(actual),
        hour
    )

    records.append(
        calculate_metrics(
            f"Fixed {hour}-Hour Baseline",
            actual,
            baseline
        )
    )

# ==================================================
# FROZEN MODEL EVALUATION
# ==================================================

records.append(
    calculate_metrics(
        "Random Forest Timing V3",
        actual,
        predicted_cases
    )
)

results = pd.DataFrame(records)

# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\nINDEPENDENT FAULT TIMING RESULTS")
print("=" * 55)

for _, row in results.iterrows():

    print("\nModel:", row["model"])

    print(
        "Exact timing accuracy:",
        f"{row['exact_timing_accuracy'] * 100:.2f}%"
    )

    print(
        "Within one hour accuracy:",
        f"{row['within_one_hour_accuracy'] * 100:.2f}%"
    )

    print(
        "Timing MAE:",
        f"{row['timing_mae']:.3f} hours"
    )

# ==================================================
# SAVE INDIVIDUAL PREDICTIONS
# ==================================================

predictions = test[
    KEYS + [
        "anomaly",
        "future_cascade_risk",
        "future_cascade_timing"
    ]
].copy()

predictions["predicted_timing"] = predicted

for i, hour in enumerate(classes):

    predictions[
        f"timing_score_{hour}h"
    ] = probabilities[:, i]

predictions["absolute_timing_error"] = np.nan

predictions.loc[
    mask,
    "absolute_timing_error"
] = np.abs(
    actual - predicted_cases
)

predictions.to_csv(
    f"{OUTPUT_DIR}/timing_independent_predictions.csv",
    index=False
)

results.to_csv(
    f"{OUTPUT_DIR}/timing_independent_results.csv",
    index=False
)

# ==================================================
# GRAPH 1: TIMING ACCURACY COMPARISON
# ==================================================

comparison = results.set_index("model")[
    [
        "exact_timing_accuracy",
        "within_one_hour_accuracy"
    ]
] * 100

comparison.columns = [
    "Exact Timing",
    "Within One Hour"
]

ax = comparison.plot(
    kind="bar",
    figsize=(12, 6),
    rot=20
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f%%"
    )

plt.ylabel("Accuracy (%)")
plt.xlabel("Model")
plt.ylim(0, 110)

plt.title(
    "Independent Fault Timing Comparison"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/timing_independent_comparison.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    actual,
    predicted_cases,
    labels=[1, 2, 3, 4]
)

fig, ax = plt.subplots(
    figsize=(8, 6)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "1 Hour",
        "2 Hours",
        "3 Hours",
        "4 Hours"
    ]
)

display.plot(
    ax=ax,
    cmap="Blues"
)

plt.title(
    "Independent Fault Timing - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/timing_independent_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 3: TIMING ERROR DISTRIBUTION
# ==================================================

errors = np.abs(
    actual - predicted_cases
)

counts = [
    np.sum(errors == h)
    for h in range(4)
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    ["0 Hours", "1 Hour", "2 Hours", "3 Hours"],
    counts
)

plt.bar_label(bars)

plt.xlabel("Absolute Timing Error")
plt.ylabel("Number of Cascade Cases")

plt.title(
    "Independent Fault Timing Error Distribution"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/timing_independent_errors.png",
    dpi=300
)

# ==================================================
# GRAPH 4: MAE COMPARISON
# ==================================================

plt.figure(figsize=(11, 6))

bars = plt.bar(
    results["model"],
    results["timing_mae"]
)

plt.bar_label(
    bars,
    fmt="%.3f"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.ylabel("Mean Absolute Error (Hours)")

plt.title(
    "Independent Fault Timing - MAE Comparison"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/timing_independent_mae.png",
    dpi=300
)

# ==================================================
# FINAL SUMMARY
# ==================================================

print("\nCONFUSION MATRIX")
print(cm)

print("\nTIMING ERROR DISTRIBUTION")

for hour, count in enumerate(counts):

    print(
        f"{hour} hour(s) error: {count}"
    )

print("\nAll independent timing results saved.")

print("Output folder:", OUTPUT_DIR)

print("\nModels retrained: No")
print("New scaler fitted: No")
print("Prediction method modified: No")

print(
    "\nINDEPENDENT FAULT TIMING COMPLETED!"
)

plt.show()