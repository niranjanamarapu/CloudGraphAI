
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load preprocessed datasets
train_df = pd.read_csv("data/train_data.csv")
test_df = pd.read_csv("data/test_data.csv")

# Predict future risk for currently normal services
train_df = train_df[train_df["anomaly"] == 0].copy()
test_df = test_df[test_df["anomaly"] == 0].copy()

# Input features
features = [
    "cpu_usage_scaled",
    "requests_scaled",
    "latency_ms_scaled",
    "cost_usd_scaled"
]

# Target variable
target = "future_cascade_risk"

# Prepare training data
X_train = train_df[features]
y_train = train_df[target]

# Prepare testing data
X_test = test_df[features]
y_test = test_df[target]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining Random Forest model...")

# Create Random Forest classifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# Train the model
model.fit(X_train, y_train)

# Generate predictions
y_pred = model.predict(X_test)

# Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nModel trained successfully!")

print("\n--- BASELINE MODEL RESULTS ---")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

# Classification report
print("\nClassification Report:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["No Future Risk", "Future Risk"],
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_test, y_pred, labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# Save trained model
joblib.dump(model, "data/baseline_model.pkl")

# Save evaluation results
results = pd.DataFrame([{
    "model": "Random Forest",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1
}])

results.to_csv(
    "data/baseline_results.csv",
    index=False
)

# Visualize confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Risk", "Future Risk"]
)

display.plot(cmap="Blues")

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "data/baseline_confusion_matrix.png",
    dpi=200
)

print("\nModel and results saved successfully!")

plt.show()
