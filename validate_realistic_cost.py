
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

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

test = pd.read_csv(
    "data/realistic_test_enhanced.csv",
    low_memory=False
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = config["features"]

targets = [
    "cost_next_1h",
    "cost_next_2h",
    "cost_next_3h",
    "cost_next_4h"
]

# ==================================================
# VERIFY REQUIRED COLUMNS
# ==================================================

for name, frame in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test)
]:

    missing = [
        column
        for column in features + targets
        if column not in frame.columns
    ]

    if missing:

        raise ValueError(
            f"{name} missing columns: {missing}"
        )

    if not np.isfinite(
        frame[features + targets].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            f"{name} contains invalid numerical values."
        )

# Check scenario separation

train_ids = set(train["scenario_id"])
val_ids = set(validation["scenario_id"])
test_ids = set(test["scenario_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

X_train = train[features]
y_train = train[targets]

X_val = validation[features]
y_val = validation[targets]

X_test = test[features]
y_test = test[targets]

print("Input features:", len(features))
print("Training records:", len(train))
print("Validation records:", len(validation))
print("Testing records:", len(test))

# ==================================================
# TRAIN RANDOM FOREST REGRESSOR V2
# ==================================================

print("\nTRAINING COST PREDICTION MODEL V2...")

model = RandomForestRegressor(
    n_estimators=150,
    max_depth=15,
    min_samples_leaf=3,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)

print("Training completed successfully.")

# ==================================================
# VALIDATION AND TEST PREDICTIONS
# ==================================================

val_predictions = model.predict(
    X_val
)

test_predictions = model.predict(
    X_test
)

# Cloud costs cannot be negative

val_predictions = np.maximum(
    val_predictions, 0
)

test_predictions = np.maximum(
    test_predictions, 0
)

# ==================================================
# PERSISTENCE BASELINE
# ==================================================

# Assume the current hourly cost remains unchanged
# for the next four hours.

val_baseline = np.repeat(
    validation["cost_usd"].to_numpy()[:, None],
    4,
    axis=1
)

test_baseline = np.repeat(
    test["cost_usd"].to_numpy()[:, None],
    4,
    axis=1
)

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual, predicted
        )
    )

    r2 = r2_score(
        actual, predicted
    )

    return mae, rmse, r2


results = []

# ==================================================
# HOUR-WISE PERFORMANCE
# ==================================================

for split, actual, predicted, baseline in [
    (
        "Validation",
        y_val.to_numpy(),
        val_predictions,
        val_baseline
    ),
    (
        "Test",
        y_test.to_numpy(),
        test_predictions,
        test_baseline
    )
]:

    for hour in range(4):

        for name, estimates in [
            ("Random Forest V2", predicted),
            ("Persistence Baseline", baseline)
        ]:

            mae, rmse, r2 = evaluate(
                actual[:, hour],
                estimates[:, hour]
            )

            results.append({
                "evaluation": split,
                "model": name,
                "horizon": hour + 1,
                "mae": mae,
                "rmse": rmse,
                "r2": r2
            })

results_df = pd.DataFrame(results)

# ==================================================
# OVERALL PERFORMANCE
# ==================================================

summary = []

for split, actual, predicted, baseline in [
    (
        "Validation",
        y_val.to_numpy(),
        val_predictions,
        val_baseline
    ),
    (
        "Test",
        y_test.to_numpy(),
        test_predictions,
        test_baseline
    )
]:

    for name, estimates in [
        ("Random Forest V2", predicted),
        ("Persistence Baseline", baseline)
    ]:

        mae, rmse, r2 = evaluate(
            actual.ravel(),
            estimates.ravel()
        )

        summary.append({
            "evaluation": split,
            "model": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2
        })

summary_df = pd.DataFrame(summary)

print("\nOVERALL COST PREDICTION RESULTS")
print("=" * 60)

print(
    summary_df.round(4).to_string(
        index=False
    )
)

# ==================================================
# BASELINE IMPROVEMENT
# ==================================================

test_summary = summary_df[
    summary_df["evaluation"] == "Test"
].set_index("model")

model_mae = test_summary.loc[
    "Random Forest V2", "mae"
]

baseline_mae = test_summary.loc[
    "Persistence Baseline", "mae"
]

improvement = (
    (baseline_mae - model_mae)
    / max(baseline_mae, 0.000001)
) * 100

print(
    f"\nTest MAE improvement over baseline: "
    f"{improvement:.2f}%"
)

# ==================================================
# SAVE INDIVIDUAL COST PREDICTIONS
# ==================================================

output = test[[
    "scenario_id",
    "hour",
    "service",
    "cost_usd"
]].copy()

for hour in range(4):

    output[
        f"predicted_cost_{hour + 1}h"
    ] = test_predictions[:, hour]

    output[
        f"actual_cost_{hour + 1}h"
    ] = y_test.iloc[:, hour].to_numpy()

output["predicted_four_hour_cost"] = (
    test_predictions.sum(axis=1)
)

output["actual_four_hour_cost"] = (
    y_test.to_numpy().sum(axis=1)
)

output["baseline_four_hour_cost"] = (
    test_baseline.sum(axis=1)
)

# ==================================================
# TOTAL CLOUD EXPENDITURE VALIDATION
# ==================================================

cloud_totals = output.groupby(
    ["scenario_id", "hour"],
    as_index=False
)[[
    "predicted_four_hour_cost",
    "actual_four_hour_cost",
    "baseline_four_hour_cost"
]].sum()

cloud_mae, cloud_rmse, cloud_r2 = evaluate(
    cloud_totals["actual_four_hour_cost"],
    cloud_totals["predicted_four_hour_cost"]
)

cloud_baseline_mae, cloud_baseline_rmse, cloud_baseline_r2 = evaluate(
    cloud_totals["actual_four_hour_cost"],
    cloud_totals["baseline_four_hour_cost"]
)

print("\nTOTAL FOUR-HOUR CLOUD COST RESULTS")
print("=" * 60)

print(f"Model MAE: ${cloud_mae:.4f}")
print(f"Model RMSE: ${cloud_rmse:.4f}")
print(f"Model R2: {cloud_r2:.4f}")
print(f"Baseline MAE: ${cloud_baseline_mae:.4f}")
print(f"Baseline RMSE: ${cloud_baseline_rmse:.4f}")
print(f"Baseline R2: {cloud_baseline_r2:.4f}")

cloud_summary = pd.DataFrame([
    {
        "model": "Random Forest V2",
        "mae": cloud_mae,
        "rmse": cloud_rmse,
        "r2": cloud_r2
    },
    {
        "model": "Persistence Baseline",
        "mae": cloud_baseline_mae,
        "rmse": cloud_baseline_rmse,
        "r2": cloud_baseline_r2
    }
])

# ==================================================
# SAVE TRAINED MODEL AND RESULTS
# ==================================================

joblib.dump(
    {
        "model": model,
        "features": features,
        "targets": targets
    },
    "data/realistic_cost_model.pkl"
)

results_df.to_csv(
    "data/realistic_cost_hourly_results.csv",
    index=False
)

summary_df.to_csv(
    "data/realistic_cost_summary.csv",
    index=False
)

output.to_csv(
    "data/realistic_cost_predictions.csv",
    index=False
)

cloud_totals.to_csv(
    "data/realistic_cloud_cost_totals.csv",
    index=False
)

cloud_summary.to_csv(
    "data/realistic_cloud_cost_summary.csv",
    index=False
)

# ==================================================
# GRAPH 1: HOUR-WISE MAE COMPARISON
# ==================================================

test_results = results_df[
    results_df["evaluation"] == "Test"
]

pivot = test_results.pivot(
    index="horizon",
    columns="model",
    values="mae"
)

pivot.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Future Cost Prediction - MAE Comparison")
plt.xlabel("Forecast Horizon (Hours)")
plt.ylabel("Mean Absolute Error ($)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_cost_mae.png",
    dpi=300
)

# ==================================================
# GRAPH 2: ACTUAL VS PREDICTED COST
# ==================================================

actual = y_test.to_numpy().ravel()
predicted = test_predictions.ravel()

plt.figure(figsize=(7, 7))

plt.scatter(
    actual,
    predicted,
    alpha=0.15,
    s=8
)

limit = max(
    actual.max(),
    predicted.max()
)

plt.plot(
    [0, limit],
    [0, limit],
    linestyle="--",
    color="red",
    label="Perfect prediction"
)

plt.xlabel("Actual Cost ($)")
plt.ylabel("Predicted Cost ($)")
plt.title("Actual vs Predicted Cloud Service Cost")
plt.legend()
plt.tight_layout()

plt.savefig(
    "data/realistic_cost_actual_vs_predicted.png",
    dpi=300
)

# ==================================================
# GRAPH 3: FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

importance.to_csv(
    "data/realistic_cost_feature_importance.csv",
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
plt.title("Cost Prediction - Top 15 Features")
plt.tight_layout()

plt.savefig(
    "data/realistic_cost_feature_importance.png",
    dpi=300
)

# ==================================================
# GRAPH 4: EXAMPLE FOUR-HOUR COST FORECAST
# ==================================================

# Select the first test snapshot with a detected
# cascade warning from the previously tested GNN.
# If unavailable, use the first test snapshot.

example = cloud_totals.iloc[0]

try:

    warnings = pd.read_csv(
        "data/realistic_final_test_predictions.csv"
    )

    warnings = warnings[
        warnings["gnn_prediction"] == 1
    ]

    if not warnings.empty:

        warning = warnings.iloc[0]

        matches = cloud_totals[
            (
                cloud_totals["scenario_id"]
                == warning["scenario_id"]
            )
            &
            (
                cloud_totals["hour"]
                == warning["hour"]
            )
        ]

        if not matches.empty:
            example = matches.iloc[0]

except FileNotFoundError:
    pass

scenario = example["scenario_id"]
hour = example["hour"]

snapshot = output[
    (output["scenario_id"] == scenario)
    &
    (output["hour"] == hour)
]

current_cost = snapshot["cost_usd"].sum()

predicted_costs = [current_cost]
actual_costs = [current_cost]

for h in range(1, 5):

    predicted_costs.append(
        snapshot[f"predicted_cost_{h}h"].sum()
    )

    actual_costs.append(
        snapshot[f"actual_cost_{h}h"].sum()
    )

plt.figure(figsize=(9, 5))

plt.plot(
    range(5),
    predicted_costs,
    marker="o",
    label="Predicted Cost"
)

plt.plot(
    range(5),
    actual_costs,
    marker="s",
    label="Actual Cost"
)

plt.plot(
    range(5),
    [current_cost] * 5,
    linestyle="--",
    label="Persistence Baseline"
)

plt.xticks(
    range(5),
    ["Current", "+1h", "+2h", "+3h", "+4h"]
)

plt.xlabel("Forecast Horizon")
plt.ylabel("Total Hourly Cloud Cost ($)")

plt.title(
    f"Cloud Cost Forecast - Scenario "
    f"{int(scenario)}, Hour {int(hour)}"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_cost_forecast_example.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nTop 10 important features:")

print(
    importance.head(10).to_string(
        index=False
    )
)

print("\nAll models and results saved successfully.")

print(
    "\nCOST PREDICTION VALIDATION COMPLETED!"
)

plt.show()
    