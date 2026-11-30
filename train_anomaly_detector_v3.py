
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = "experiments/v3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET = "anomaly"

KEYS = ["scenario_id", "hour", "service"]

RAW_FEATURES = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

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

features = config["features"]

print("Input features:", len(features))
print("Training records:", len(train))
print("Validation records:", len(validation))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

assert set(train["scenario_id"]).isdisjoint(
    set(validation["scenario_id"])
)

for feature in features:

    name = feature.lower()

    forbidden = [
        "anomaly",
        "root_cause",
        "future",
        "next_",
        "fault_timing",
        "cascade_event",
        "scenario_id"
    ]

    if any(word in name for word in forbidden):

        raise ValueError(
            f"Potential label leakage: {feature}"
        )

assert np.isfinite(
    train[features].to_numpy(dtype=float)
).all()

assert np.isfinite(
    validation[features].to_numpy(dtype=float)
).all()

assert not train.duplicated(KEYS).any()
assert not validation.duplicated(KEYS).any()

X_train = train[features]
y_train = train[TARGET].astype(int)

X_val = validation[features]
y_val = validation[TARGET].astype(int)

print("\nTRAINING CLASS DISTRIBUTION")
print(y_train.value_counts())

# ==================================================
# EXISTING STATISTICAL ANOMALY DETECTOR
# ==================================================

normal_train = train[
    train[TARGET] == 0
]

means = normal_train.groupby(
    "service"
)[RAW_FEATURES].mean()

stds = normal_train.groupby(
    "service"
)[RAW_FEATURES].std().clip(lower=0.000001)

severity = np.zeros(len(validation))

for service in validation["service"].unique():

    mask = (
        validation["service"] == service
    )

    values = validation.loc[
        mask, RAW_FEATURES
    ].to_numpy()

    z_scores = (
        values - means.loc[service].to_numpy()
    ) / stds.loc[service].to_numpy()

    severity[mask.to_numpy()] = (
        np.maximum(z_scores, 0).mean(axis=1)
    )

old_predictions = (
    severity >= 1.5
).astype(int)

# ==================================================
# TRAIN RANDOM FOREST V3
# ==================================================

print("\nTRAINING ANOMALY DETECTOR V3...")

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
# VALIDATION SCORES
# ==================================================

scores = model.predict_proba(X_val)[:, 1]

# ==================================================
# THRESHOLD OPTIMIZATION
# ==================================================

thresholds = np.arange(
    0.01, 1.00, 0.01
)

threshold_results = []

for threshold in thresholds:

    predictions = (
        scores >= threshold
    ).astype(int)

    threshold_results.append({
        "threshold": threshold,

        "precision": precision_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            y_val,
            predictions,
            zero_division=0
        ),

        "f1_score": f1_score(
            y_val,
            predictions,
            zero_division=0
        )
    })

threshold_df = pd.DataFrame(
    threshold_results
)

# Prefer thresholds maintaining at least
# 85% anomaly recall.

eligible = threshold_df[
    threshold_df["recall"] >= 0.85
]

if not eligible.empty:

    best = eligible.sort_values(
        ["f1_score", "precision"],
        ascending=False
    ).iloc[0]

else:

    print(
        "Warning: Recall target not achieved."
    )

    best = threshold_df.sort_values(
        "f1_score",
        ascending=False
    ).iloc[0]

best_threshold = float(
    best["threshold"]
)

new_predictions = (
    scores >= best_threshold
).astype(int)

print(
    "\nSelected threshold:",
    round(best_threshold, 2)
)

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(name, actual, predicted, score):

    result = {
        "model": name,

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
        ),

        "average_precision":
            average_precision_score(
                actual, score
            )
    }

    print("\n" + name.upper())
    print("=" * 45)

    for key, value in result.items():

        if key != "model":

            print(
                f"{key}: {value * 100:.2f}%"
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

# ==================================================
# COMPARE OLD AND NEW DETECTORS
# ==================================================

old_results = evaluate(
    "Statistical Detector V2",
    y_val,
    old_predictions,
    severity
)

new_results = evaluate(
    "Random Forest Detector V3",
    y_val,
    new_predictions,
    scores
)

comparison = pd.DataFrame([
    old_results,
    new_results
])

# ==================================================
# CHECK CASCADE WARNING SUPPRESSION
# ==================================================

risk_mask = (
    validation["future_cascade_risk"] == 1
).to_numpy()

old_suppressed = int(
    (
        risk_mask
        & (old_predictions == 1)
    ).sum()
)

new_suppressed = int(
    (
        risk_mask
        & (new_predictions == 1)
    ).sum()
)

print("\nCASCADE RISK SUPPRESSION")
print("=" * 45)

print(
    "Actual future cascade-risk samples:",
    int(risk_mask.sum())
)

print(
    "Suppressed by V2 detector:",
    old_suppressed
)

print(
    "Suppressed by V3 detector:",
    new_suppressed
)

print(
    "Reduction in suppressed risk samples:",
    old_suppressed - new_suppressed
)

# ==================================================
# SAVE MODEL
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": best_threshold
    },
    f"{OUTPUT_DIR}/anomaly_detector_v3.pkl"
)

comparison.to_csv(
    f"{OUTPUT_DIR}/anomaly_comparison.csv",
    index=False
)

threshold_df.to_csv(
    f"{OUTPUT_DIR}/anomaly_threshold_results.csv",
    index=False
)

predictions_df = validation[KEYS].copy()

predictions_df["actual_anomaly"] = (
    y_val.to_numpy()
)

predictions_df["v2_prediction"] = (
    old_predictions
)

predictions_df["v3_score"] = scores

predictions_df["v3_prediction"] = (
    new_predictions
)

predictions_df.to_csv(
    f"{OUTPUT_DIR}/anomaly_validation_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: MODEL COMPARISON
# ==================================================

metrics = [
    "precision",
    "recall",
    "f1_score",
    "average_precision"
]

ax = (
    comparison.set_index("model")[metrics] * 100
).T.plot(
    kind="bar",
    figsize=(11, 6)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f"
    )

plt.title(
    "Anomaly Detection - V2 vs V3 Validation"
)

plt.ylabel("Performance (%)")
plt.xticks(rotation=0)
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/anomaly_comparison.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, predicted, title in [
    (
        axes[0],
        old_predictions,
        "Statistical Detector V2"
    ),
    (
        axes[1],
        new_predictions,
        "Random Forest Detector V3"
    )
]:

    cm = confusion_matrix(
        y_val,
        predicted,
        labels=[0, 1]
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Normal",
            "Abnormal"
        ]
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(title)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/anomaly_confusion_matrices.png",
    dpi=300
)

# ==================================================
# GRAPH 3: THRESHOLD OPTIMIZATION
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

plt.xlabel("Classification Threshold")
plt.ylabel("Score")

plt.title(
    "Anomaly Detector V3 - Threshold Optimization"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/anomaly_threshold.png",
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
    f"{OUTPUT_DIR}/anomaly_feature_importance.csv",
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
    "Anomaly Detector V3 - Top 15 Features"
)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/anomaly_feature_importance.png",
    dpi=300
)

# ==================================================
# GRAPH 5: PRECISION RECALL CURVE
# ==================================================

plt.figure(figsize=(9, 6))

for name, score in [
    ("Statistical V2", severity),
    ("Random Forest V3", scores)
]:

    precision, recall, _ = (
        precision_recall_curve(
            y_val, score
        )
    )

    ap = average_precision_score(
        y_val, score
    )

    plt.plot(
        recall,
        precision,
        label=f"{name} (AP={ap:.3f})"
    )

plt.axhline(
    y_val.mean(),
    linestyle="--",
    color="gray",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Anomaly Detection - Precision Recall")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/anomaly_precision_recall.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll V3 results saved successfully.")

print("Output folder:", OUTPUT_DIR)

print(
    "Original V2 models remain unchanged."
)

print(
    "Test dataset has not been accessed."
)

print(
    "\nANOMALY DETECTOR V3 TRAINING COMPLETED!"
)

plt.show()
