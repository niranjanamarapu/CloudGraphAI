
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    average_precision_score
)

# ==================================================
# LOAD ENHANCED DATA
# ==================================================

train = pd.read_csv("data/train_enhanced.csv")
test = pd.read_csv("data/test_enhanced.csv")

# ==================================================
# FEATURE SELECTION
# ==================================================

metrics = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

features = metrics.copy()

for metric in metrics:

    features.extend([
        f"{metric}_lag1",
        f"{metric}_change",
        f"{metric}_rolling_mean",
        f"{metric}_rolling_std",
        f"upstream_{metric}_max"
    ])

target = "future_cascade_risk"

# Include service identity
services = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

for service in services:

    column = f"service_{service}"

    train[column] = (
        train["service"] == service
    ).astype(int)

    test[column] = (
        test["service"] == service
    ).astype(int)

    features.append(column)

# ==================================================
# SCENARIO-BASED VALIDATION SPLIT
# ==================================================

scenario_ids = sorted(
    train["scenario_id"].unique()
)

train_ids, val_ids = train_test_split(
    scenario_ids,
    test_size=0.2,
    random_state=42
)

training = train[
    train["scenario_id"].isin(train_ids)
].copy()

validation = train[
    train["scenario_id"].isin(val_ids)
].copy()

# Predict future risks for currently normal services
training = training[
    training["anomaly"] == 0
]

validation = validation[
    validation["anomaly"] == 0
]

testing = test[
    test["anomaly"] == 0
].copy()

X_train = training[features]
y_train = training[target].astype(int)

X_val = validation[features]
y_val = validation[target].astype(int)

X_test = testing[features]
y_test = testing[target].astype(int)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTotal input features:", len(features))

# ==================================================
# TRAIN OPTIMIZED RANDOM FOREST
# ==================================================

print("\nTraining optimized Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ==================================================
# VALIDATION-BASED THRESHOLD OPTIMIZATION
# ==================================================

val_scores = model.predict_proba(X_val)[:, 1]

best_threshold = 0.5
best_f1 = -1

for threshold in np.arange(0.05, 0.96, 0.01):

    predictions = (
        val_scores >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    if score > best_f1:

        best_f1 = score
        best_threshold = threshold

print("\nBest validation threshold:",
      round(best_threshold, 2))

print("Validation F1-score:",
      round(best_f1 * 100, 2), "%")

# ==================================================
# FINAL TEST EVALUATION
# ==================================================

test_scores = model.predict_proba(X_test)[:, 1]

y_pred = (
    test_scores >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

ap = average_precision_score(
    y_test, test_scores
)

print("\nOPTIMIZED RANDOM FOREST RESULTS")
print("-" * 40)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"Average Precision: {ap * 100:.2f}%")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# ==================================================
# SAVE MODEL
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "threshold": float(best_threshold),
        "train_scenarios": train_ids,
        "validation_scenarios": val_ids
    },
    "data/optimized_rf_model.pkl"
)

# ==================================================
# SAVE RESULTS
# ==================================================

results = pd.DataFrame([{
    "model": "Optimized Random Forest",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "average_precision": ap
}])

results.to_csv(
    "data/optimized_rf_results.csv",
    index=False
)

# ==================================================
# CONFUSION MATRIX VISUALIZATION
# ==================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Future Risk"]
)

disp.plot(cmap="Blues")

plt.title("Optimized Random Forest")
plt.tight_layout()

plt.savefig(
    "data/optimized_rf_confusion_matrix.png",
    dpi=300
)

print("\nModel and results saved successfully.")

plt.show()
