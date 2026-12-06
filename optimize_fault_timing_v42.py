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
OUT = Path("experiments/v42/timing_optimized")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - TIMING OPTIMIZATION")
print("=" * 60)

# Reuse original feature preparation without training
tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))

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

module = ast.Module(body=safe_nodes, type_ignores=[])
namespace = {"__name__": "timing_features"}

exec(compile(module, str(SOURCE), "exec"), namespace)

prepare = namespace["prepare"]

# Load existing model
model = joblib.load(MODEL)

print("Existing model loaded")
print("Timing classes:", model.classes_)

# Validation data only
X_val, y_val, scenario_ids = prepare("validation")

assert X_val.shape[1] == model.n_features_in_
assert np.isfinite(X_val).all()

print("Validation samples:", len(y_val))

# Existing model probabilities
probabilities = model.predict_proba(X_val)
classes = np.asarray(model.classes_)

# Method 1: Original prediction
original = model.predict(X_val)

# Method 2: MAE-focused median prediction
cumulative = np.cumsum(probabilities, axis=1)
median_indices = np.argmax(cumulative >= 0.5, axis=1)
median_prediction = classes[median_indices]

# Method 3: Rounded expected timing
expected = probabilities @ classes
mean_prediction = np.clip(
    np.rint(expected), 1, 4
).astype(int)

# Method 4: Constant baseline
baseline = np.full(len(y_val), 2)

methods = {
    "constant_baseline": baseline,
    "original_random_forest": original,
    "probability_median": median_prediction,
    "probability_mean": mean_prediction,
}

results = []

baseline_mae = np.mean(np.abs(y_val - baseline))

for name, prediction in methods.items():

    errors = np.abs(y_val - prediction)
    mae = float(np.mean(errors))

    results.append({
        "method": name,
        "mae_hours": mae,
        "exact_accuracy": float(np.mean(errors == 0)),
        "within_one_hour": float(np.mean(errors <= 1)),
        "mae_improvement_pct": float(
            100 * (baseline_mae - mae) / baseline_mae
        ),
    })

table = pd.DataFrame(results)
table = table.sort_values("mae_hours")

print("\nTIMING OPTIMIZATION RESULTS")
print(table.to_string(index=False))

best = table.iloc[0].to_dict()

table.to_csv(
    OUT / "timing_comparison.csv",
    index=False
)

with open(OUT / "selected_method.json", "w") as f:
    json.dump(best, f, indent=4)

print("\nSelected method:", best["method"])
print("Best validation MAE:", best["mae_hours"])

print("\nModel retraining: NO")
print("Original model unchanged")
print("Test dataset not accessed by evaluation")
print("Results saved in:", OUT)

print("\nTIMING OPTIMIZATION COMPLETED")