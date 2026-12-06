import ast
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

SOURCE = Path("train_fault_timing_v42.py")

MODEL = Path(
    "experiments/v42/fault_timing/fault_timing_model.pkl"
)

SELECTED = Path(
    "experiments/v42/timing_optimized/selected_method.json"
)

OUT = Path("experiments/v42/timing_test_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - FINAL TIMING EVALUATION")
print("=" * 60)

# Load validation-selected method
with open(SELECTED) as f:
    selected = json.load(f)

assert selected["method"] == "probability_mean"

# Reuse original feature preparation
tree = ast.parse(
    SOURCE.read_text(encoding="utf-8-sig")
)

safe_nodes = []

for node in tree.body:

    if isinstance(node, (ast.Import, ast.ImportFrom)):
        safe_nodes.append(node)

    elif isinstance(node, ast.FunctionDef):
        safe_nodes.append(node)

        if node.name == "prepare":
            break

    elif isinstance(node, ast.Assign):
        safe_nodes.append(node)

module = ast.Module(
    body=safe_nodes,
    type_ignores=[]
)

namespace = {"__name__": "timing_features"}

exec(
    compile(module, str(SOURCE), "exec"),
    namespace
)

prepare = namespace["prepare"]

# Load frozen timing model
model = joblib.load(MODEL)

# Prepare held-out test data
X_test, y_test, scenario_ids = prepare("test")

assert len(scenario_ids) == 300
assert X_test.shape[1] == model.n_features_in_
assert np.isfinite(X_test).all()
assert np.isin(y_test, [1, 2, 3, 4]).all()

print("\nTest scenarios:", len(scenario_ids))
print("Positive timing samples:", len(y_test))

# Probability-based timing prediction
probabilities = model.predict_proba(X_test)
classes = np.asarray(model.classes_)

expected = probabilities @ classes

predictions = np.clip(
    np.rint(expected), 1, 4
).astype(int)

# Fixed reference methods
original = model.predict(X_test)
baseline = np.full(len(y_test), 2)

baseline_mae = np.mean(
    np.abs(y_test - baseline)
)

methods = {
    "constant_baseline": baseline,
    "original_random_forest": original,
    "optimized_probability_mean": predictions
}

results = []

for name, prediction in methods.items():

    errors = np.abs(y_test - prediction)
    mae = float(np.mean(errors))

    results.append({
        "method": name,
        "mae_hours": mae,
        "exact_accuracy": float(
            np.mean(errors == 0)
        ),
        "within_one_hour": float(
            np.mean(errors <= 1)
        ),
        "mae_improvement_pct": float(
            100 * (baseline_mae - mae)
            / baseline_mae
        )
    })

table = pd.DataFrame(results)

print("\nHELD-OUT TIMING RESULTS")
print(table.to_string(index=False))

table.to_csv(
    OUT / "timing_test_comparison.csv",
    index=False
)

pd.DataFrame({
    "actual_hour": y_test,
    "predicted_hour": predictions,
    "absolute_error": np.abs(
        y_test - predictions
    )
}).to_csv(
    OUT / "timing_test_predictions.csv",
    index=False
)

print("\nFINAL VERIFICATION")
print("Selected method: probability_mean")
print("Model retraining: NO")
print("Test-based optimization: NO")
print("Original model unchanged")
print("Results saved in:", OUT)

print("\nTIMING TEST EVALUATION COMPLETED")