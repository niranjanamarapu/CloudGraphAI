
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
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay
)

# ==================================================
# LOAD VERSION 2 DATASETS
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv"
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv"
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = config["features"]

target = "future_cascade_risk"

# ==================================================
# SELECT CURRENTLY NORMAL SERVICES
# ==================================================

train = train[
    train["anomaly"] == 0
].copy()

validation = validation[
    validation["anomaly"] == 0
].copy()

X_train = train[features]
y_train = train[target].astype(int)

X_val = validation[features]
y_val = validation[target].astype(int)

print("Total input features:", len(features))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())

# ==================================================
# TRAIN RANDOM FOREST V2
# ==================================================

print("\nTraining Random Forest V2...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training completed.")

# ==================================================
# VALIDATION RISK SCORES
# ==================================================

val_scores = model.predict_proba(
    X_val
)[:, 1]

# ==================================================
# OPTIMIZE CLASSIFICATION THRESHOLD
# ==================================================

best_threshold = 0.5
best_f1 = -1

thresholds = np.arange(
    0.01, 1.0, 0.01
)

f1_values = []

for threshold in thresholds:

    predictions = (
        val_scores >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    f1_values.append(score)

    if score > best_f1:

        best_f1 = score
        best_threshold = threshold

print(
    "\nBest validation threshold:",
    round(best_threshold, 2)
)

# ==================================================
# VALIDATION PERFORMANCE
# ==================================================

y_pred = (
    val_scores >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_val, y_pred
)

precision = precision_score(
    y_val, y_pred, zero_division=0
)

recall = recall_score(
    y_val, y_pred, zero_division=0
)

f1 = f1_score(
    y_val, y_pred, zero_division=0
)

ap = average_precision_score(
    y_val, val_scores
)

print("\nRANDOM FOREST V2 VALIDATION RESULTS")
print("=" * 45)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"Average Precision: {ap * 100:.2f}%")

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# ==================================================
# SAVE TRAINED MODEL
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": float(best_threshold),
        "target": target
    },
    "data/realistic_rf_model.pkl"
)

# ==================================================
# SAVE VALIDATION RESULTS
# ==================================================

results = pd.DataFrame([{
    "model": "Random Forest V2",
    "evaluation": "validation",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "average_precision": ap,
    "threshold": best_threshold
}])

results.to_csv(
    "data/realistic_rf_validation_results.csv",
    index=False
)

# ==================================================
# CONFUSION MATRIX
# ==================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Cascade Risk",
        "Future Cascade Risk"
    ]
)

disp.plot(cmap="Blues")

plt.title("Random Forest V2 - Validation")
plt.tight_layout()

plt.savefig(
    "data/realistic_rf_confusion_matrix.png",
    dpi=300
)

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    "data/realistic_rf_feature_importance.csv",
    index=False
)

top_features = importance.head(15)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.gca().invert_yaxis()

plt.xlabel("Feature Importance")
plt.title("Random Forest V2 - Top 15 Features")
plt.tight_layout()

plt.savefig(
    "data/realistic_rf_feature_importance.png",
    dpi=300
)

# ==================================================
# THRESHOLD OPTIMIZATION GRAPH
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    thresholds,
    f1_values,
    label="Validation F1-score"
)

plt.axvline(
    best_threshold,
    linestyle="--",
    color="red",
    label="Selected threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("F1-score")
plt.title("Random Forest V2 - Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_rf_threshold.png",
    dpi=300
)

# ==================================================
# PRECISION-RECALL CURVE
# ==================================================

PrecisionRecallDisplay.from_predictions(
    y_val,
    val_scores
)

plt.axhline(
    y_val.mean(),
    linestyle="--",
    color="gray",
    label="Positive class prevalence"
)

plt.title("Random Forest V2 - Precision Recall")
plt.legend()
plt.tight_layout()

plt.savefig(
    "data/realistic_rf_precision_recall.png",
    dpi=300
)

print("\nTop 10 important features:")
print(importance.head(10).to_string(index=False))

print("\nModel and validation results saved.")
print("Test dataset remains untouched.")
print("\nRANDOM FOREST V2 TRAINING COMPLETED!")

plt.show()
