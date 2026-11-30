import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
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

MODEL_DIR = Path("experiments/v3_frozen")
OUTPUT_DIR = Path("experiments/independent_test")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# LOAD INDEPENDENT DATASET
# ==================================================

df = pd.read_csv(
    OUTPUT_DIR / "enhanced_test.csv",
    low_memory=False
)

print("Independent records:", len(df))

print(
    "Independent scenarios:",
    df["scenario_id"].nunique()
)

# ==================================================
# LOAD FROZEN ANOMALY DETECTOR
# ==================================================

bundle = joblib.load(
    MODEL_DIR / "anomaly_detector_v3.pkl"
)

model = bundle["model"]
features = bundle["features"]
threshold = bundle["threshold"]

print("\nModel:", type(model).__name__)
print("Input features:", len(features))
print("Frozen threshold:", threshold)

# ==================================================
# VERIFY FEATURE COMPATIBILITY
# ==================================================

missing = [
    feature for feature in features
    if feature not in df.columns
]

if missing:
    raise ValueError(
        f"Missing features: {missing}"
    )

X = df[features]

if not np.isfinite(
    X.to_numpy(dtype=float)
).all():
    raise ValueError("Invalid input features")

y = df["anomaly"].astype(int)

# ==================================================
# INDEPENDENT MODEL PREDICTIONS
# ==================================================

positive_index = list(
    model.classes_
).index(1)

scores = model.predict_proba(X)[
    :, positive_index
]

predictions = (
    scores >= threshold
).astype(int)

# ==================================================
# PERFORMANCE EVALUATION
# ==================================================

results = {
    "model": "Anomaly Detector V3 Independent",

    "accuracy": accuracy_score(
        y, predictions
    ),

    "precision": precision_score(
        y, predictions, zero_division=0
    ),

    "recall": recall_score(
        y, predictions, zero_division=0
    ),

    "f1_score": f1_score(
        y, predictions, zero_division=0
    ),

    "average_precision": average_precision_score(
        y, scores
    )
}

print("\n" + "=" * 50)
print("INDEPENDENT ANOMALY DETECTION RESULTS")
print("=" * 50)

for metric, value in results.items():

    if metric != "model":

        print(
            f"{metric}: {value * 100:.2f}%"
        )

# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y, predictions, labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix:")
print(cm)

print("\nTrue Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

# ==================================================
# CASCADE WARNING SUPPRESSION ANALYSIS
# ==================================================

future_risk = (
    (df["anomaly"] == 0) &
    (df["future_cascade_risk"] == 1)
)

suppressed = (
    future_risk &
    (predictions == 1)
)

total_risks = int(future_risk.sum())
suppressed_count = int(suppressed.sum())

suppression_rate = (
    suppressed_count / total_risks
    if total_risks > 0 else 0
)

print("\nCASCADE WARNING SUPPRESSION")
print("=" * 50)

print(
    "Actual future cascade-risk samples:",
    total_risks
)

print(
    "Potentially suppressed risk samples:",
    suppressed_count
)

print(
    "Suppression rate:",
    f"{suppression_rate * 100:.2f}%"
)

results["actual_cascade_risks"] = total_risks
results["suppressed_risks"] = suppressed_count
results["suppression_rate"] = suppression_rate

# ==================================================
# SAVE RESULTS
# ==================================================

pd.DataFrame([results]).to_csv(
    OUTPUT_DIR / "detector_results.csv",
    index=False
)

output = df[
    [
        "scenario_id",
        "hour",
        "service",
        "anomaly",
        "future_cascade_risk"
    ]
].copy()

output["anomaly_score"] = scores
output["predicted_anomaly"] = predictions

output.to_csv(
    OUTPUT_DIR / "detector_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: CONFUSION MATRIX
# ==================================================

fig, ax = plt.subplots(figsize=(7, 6))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Abnormal"]
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

ax.set_title(
    "Anomaly Detector V3 - Independent Test"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "detector_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 2: PERFORMANCE METRICS
# ==================================================

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "average_precision"
]

values = [
    results[m] * 100 for m in metrics
]

plt.figure(figsize=(10, 5))

bars = plt.bar(metrics, values)

plt.bar_label(
    bars,
    fmt="%.2f%%",
    padding=3
)

plt.ylim(0, 110)
plt.ylabel("Performance (%)")

plt.title(
    "Anomaly Detector V3 - Independent Performance"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "detector_performance.png",
    dpi=300
)

# ==================================================
# GRAPH 3: PRECISION-RECALL CURVE
# ==================================================

precision, recall, _ = (
    precision_recall_curve(y, scores)
)

plt.figure(figsize=(7, 6))

plt.plot(
    recall,
    precision,
    label=(
        f"V3 Detector "
        f"(AP={results['average_precision']:.3f})"
    )
)

plt.axhline(
    y.mean(),
    linestyle="--",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")

plt.title(
    "Independent Test - Precision Recall"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "detector_precision_recall.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll independent results saved.")
print("Output folder:", OUTPUT_DIR)

print("\nModels retrained: No")
print("Thresholds modified: No")

print(
    "\nINDEPENDENT ANOMALY TEST COMPLETED!"
)

plt.show()