
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_DIR = Path("experiments/v3_frozen")
OUTPUT_DIR = Path("experiments/independent_test")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = ["scenario_id", "hour", "service"]

# ==================================================
# LOAD DATASET AND FROZEN MODEL
# ==================================================

print("Starting independent cost evaluation...")

test = pd.read_csv(
    OUTPUT_DIR / "enhanced_test.csv",
    low_memory=False
)

config = joblib.load(
    MODEL_DIR / "realistic_cost_model.pkl"
)

model = config["model"]
features = list(config["features"])
targets = list(config["targets"])

print("Model:", type(model).__name__)
print("Input features:", len(features))
print("Independent records:", len(test))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

assert not test.duplicated(KEYS).any()

assert targets == [
    "cost_next_1h",
    "cost_next_2h",
    "cost_next_3h",
    "cost_next_4h"
]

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

    if any(word in feature.lower()
           for word in forbidden):

        raise ValueError(
            f"Potential leakage: {feature}"
        )

    if feature not in test.columns:

        raise ValueError(
            f"Missing feature: {feature}"
        )

assert np.isfinite(
    test[features].to_numpy(dtype=float)
).all()

assert np.isfinite(
    test[targets].to_numpy(dtype=float)
).all()

print("Data safety checks passed.")

# ==================================================
# PREDICT FUTURE COST
# ==================================================

actual = test[targets].to_numpy(dtype=float)

predicted = np.asarray(
    model.predict(test[features])
)

assert predicted.shape == actual.shape
assert np.isfinite(predicted).all()

baseline = np.repeat(
    test["cost_usd"].to_numpy().reshape(-1, 1),
    4,
    axis=1
)

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def calculate_metrics(y_true, y_pred):

    return {
        "mae": mean_absolute_error(
            y_true, y_pred
        ),
        "rmse": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "r2_score": r2_score(
            y_true, y_pred
        )
    }


# ==================================================
# HORIZON-WISE EVALUATION
# ==================================================

records = []

print("\nINDEPENDENT COST FORECASTING")
print("=" * 50)

for h in range(4):

    model_metrics = calculate_metrics(
        actual[:, h],
        predicted[:, h]
    )

    base_metrics = calculate_metrics(
        actual[:, h],
        baseline[:, h]
    )

    improvement = (
        (base_metrics["mae"] - model_metrics["mae"])
        / max(base_metrics["mae"], 1e-10)
    ) * 100

    records.append({
        "model": "Persistence Baseline",
        "horizon": h + 1,
        **base_metrics,
        "mae_improvement_percent": 0
    })

    records.append({
        "model": "Random Forest V2",
        "horizon": h + 1,
        **model_metrics,
        "mae_improvement_percent": improvement
    })

    print(f"\nFORECAST: +{h + 1} HOUR(S)")
    print(f"Baseline MAE: ${base_metrics['mae']:.4f}")
    print(f"Model MAE: ${model_metrics['mae']:.4f}")
    print(f"Model RMSE: ${model_metrics['rmse']:.4f}")
    print(f"Model R2: {model_metrics['r2_score']:.4f}")
    print(f"MAE improvement: {improvement:.2f}%")

results = pd.DataFrame(records)

# ==================================================
# OVERALL PERFORMANCE
# ==================================================

overall = calculate_metrics(
    actual.ravel(),
    predicted.ravel()
)

base_overall = calculate_metrics(
    actual.ravel(),
    baseline.ravel()
)

overall_improvement = (
    (base_overall["mae"] - overall["mae"])
    / max(base_overall["mae"], 1e-10)
) * 100

print("\nOVERALL COST FORECAST PERFORMANCE")
print("=" * 50)

print(f"Baseline MAE: ${base_overall['mae']:.4f}")
print(f"Model MAE: ${overall['mae']:.4f}")
print(f"Model RMSE: ${overall['rmse']:.4f}")
print(f"Model R2: {overall['r2_score']:.4f}")
print(f"MAE improvement: {overall_improvement:.2f}%")

summary = pd.DataFrame([{
    "model": "Random Forest V2",
    "evaluation": "independent_test",
    **overall,
    "baseline_mae": base_overall["mae"],
    "baseline_rmse": base_overall["rmse"],
    "baseline_r2": base_overall["r2_score"],
    "mae_improvement_percent": overall_improvement
}])

# ==================================================
# CASCADE-RISK SUBSET EVALUATION
# ==================================================

risk_mask = (
    test["future_cascade_risk"] == 1
).to_numpy()

risk_records = []

print("\nCASCADE-RISK COST FORECASTING")
print("=" * 50)

print("Cascade-risk samples:", risk_mask.sum())

if risk_mask.any():

    for h in range(4):

        model_mae = mean_absolute_error(
            actual[risk_mask, h],
            predicted[risk_mask, h]
        )

        base_mae = mean_absolute_error(
            actual[risk_mask, h],
            baseline[risk_mask, h]
        )

        improvement = (
            (base_mae - model_mae)
            / max(base_mae, 1e-10)
        ) * 100

        risk_records.append({
            "horizon": h + 1,
            "model_mae": model_mae,
            "baseline_mae": base_mae,
            "mae_improvement_percent": improvement
        })

        print(
            f"+{h + 1}h | "
            f"Model MAE: ${model_mae:.4f} | "
            f"Baseline MAE: ${base_mae:.4f} | "
            f"Improvement: {improvement:.2f}%"
        )

risk_results = pd.DataFrame(
    risk_records,
    columns=[
        "horizon",
        "model_mae",
        "baseline_mae",
        "mae_improvement_percent"
    ]
)

# ==================================================
# SAVE INDIVIDUAL PREDICTIONS
# ==================================================

predictions = test[
    KEYS + ["cost_usd"]
].copy()

for h in range(4):

    predictions[f"actual_cost_{h + 1}h"] = (
        actual[:, h]
    )

    predictions[f"predicted_cost_{h + 1}h"] = (
        predicted[:, h]
    )

    predictions[f"baseline_cost_{h + 1}h"] = (
        baseline[:, h]
    )

predictions.to_csv(
    OUTPUT_DIR / "cost_independent_predictions.csv",
    index=False
)

results.to_csv(
    OUTPUT_DIR / "cost_independent_results.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "cost_independent_summary.csv",
    index=False
)

risk_results.to_csv(
    OUTPUT_DIR / "cost_independent_cascade_results.csv",
    index=False
)

# ==================================================
# GRAPH 1: MAE COMPARISON
# ==================================================

comparison = results.pivot(
    index="horizon",
    columns="model",
    values="mae"
)

ax = comparison.plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f")

plt.xlabel("Forecast Horizon (Hours)")
plt.ylabel("Mean Absolute Error ($)")
plt.title("Independent Cost Forecasting - MAE")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cost_independent_mae.png",
    dpi=300
)

# ==================================================
# GRAPH 2: RMSE COMPARISON
# ==================================================

comparison = results.pivot(
    index="horizon",
    columns="model",
    values="rmse"
)

ax = comparison.plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f")

plt.xlabel("Forecast Horizon (Hours)")
plt.ylabel("RMSE ($)")
plt.title("Independent Cost Forecasting - RMSE")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cost_independent_rmse.png",
    dpi=300
)

# ==================================================
# GRAPH 3: ACTUAL VS PREDICTED
# ==================================================

rng = np.random.default_rng(42)

flat_actual = actual.ravel()
flat_predicted = predicted.ravel()

indices = rng.choice(
    len(flat_actual),
    size=min(5000, len(flat_actual)),
    replace=False
)

plt.figure(figsize=(8, 7))

plt.scatter(
    flat_actual[indices],
    flat_predicted[indices],
    alpha=0.25,
    s=12
)

minimum = min(
    flat_actual.min(),
    flat_predicted.min()
)

maximum = max(
    flat_actual.max(),
    flat_predicted.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Cost ($)")
plt.ylabel("Predicted Cost ($)")
plt.title("Independent Actual vs Predicted Cost")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cost_independent_scatter.png",
    dpi=300
)

# ==================================================
# GRAPH 4: CASCADE-RISK COST FORECASTING
# ==================================================

if not risk_results.empty:

    ax = risk_results.set_index("horizon")[
        ["baseline_mae", "model_mae"]
    ].plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f")

    plt.xlabel("Forecast Horizon (Hours)")
    plt.ylabel("MAE ($)")
    plt.title("Cost Forecasting During Cascade Risk")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cost_independent_cascade_mae.png",
        dpi=300
    )

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll independent cost results saved.")
print("Output folder:", OUTPUT_DIR)
print("Models retrained: No")
print("Model parameters modified: No")

print("\nINDEPENDENT COST FORECASTING COMPLETED!")

plt.show()
