
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = "experiments/v3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

KEYS = ["scenario_id", "hour", "service"]

TARGET = "cascade_timing_v3"

# ==================================================
# LOAD DATA
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv",
    low_memory=False
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv",
    low_memory=False
)

raw = pd.read_csv(
    "data/realistic_cloud_metrics.csv",
    low_memory=False
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = list(config["features"])

assert set(train["scenario_id"]).isdisjoint(
    set(validation["scenario_id"])
)

# Restrict raw observations to training and validation.
# Test observations are not used for fitting or scoring.

allowed_ids = set(train["scenario_id"]).union(
    set(validation["scenario_id"])
)

raw = raw[
    raw["scenario_id"].isin(allowed_ids)
].copy()

print("Input features:", len(features))
print("Training records:", len(train))
print("Validation records:", len(validation))

# ==================================================
# FEATURE SAFETY CHECK
# ==================================================

for feature in features:

    forbidden = [
        "anomaly",
        "root_cause",
        "future",
        "next_",
        "fault_timing",
        "cascade_event",
        "scenario_id"
    ]

    if any(
        word in feature.lower()
        for word in forbidden
    ):

        raise ValueError(
            f"Potential label leakage: {feature}"
        )

# ==================================================
# GENERATE FAULT TIMING LABELS
# ==================================================

# 0 = No future cascade
# 1 = Cascade starts in 1 hour
# 2 = Cascade starts in 2 hours
# 3 = Cascade starts in 3 hours
# 4 = Cascade starts in 4 hours

assert not raw.duplicated(KEYS).any()

lookup = raw.set_index(KEYS)[
    ["anomaly", "root_cause"]
].to_dict("index")


def create_timing_labels(frame):

    frame = frame.copy()

    timing = []

    for row in frame.itertuples(index=False):

        scenario = row.scenario_id
        hour = row.hour
        service = row.service

        future_rows = [
            lookup.get(
                (scenario, hour + h, service)
            )
            for h in range(1, 5)
        ]

        if any(
            item is None for item in future_rows
        ):

            timing.append(np.nan)
            continue

        label = 0

        if row.anomaly == 0:

            for h, future in enumerate(
                future_rows, start=1
            ):

                if future["anomaly"] == 1:

                    if future["root_cause"] == 0:

                        label = h

                    break

        timing.append(label)

    frame[TARGET] = timing

    frame = frame.dropna(
        subset=[TARGET]
    ).copy()

    frame[TARGET] = frame[TARGET].astype(int)

    return frame


train = create_timing_labels(train)

validation = create_timing_labels(validation)

# ==================================================
# PREPARE TIMING DATA
# ==================================================

# Train timing models only on actual future cascades.
# Ground-truth labels are used for training and
# conditional validation, not deployment decisions.

train_cases = train[
    train[TARGET] > 0
].copy()

val_cases = validation[
    validation[TARGET] > 0
].copy()

assert not train_cases.empty
assert not val_cases.empty

X_train = train_cases[features]

y_train = train_cases[TARGET]

X_val = val_cases[features]

y_val = val_cases[TARGET]

print("\nTRAINING TIMING DISTRIBUTION")
print(y_train.value_counts().sort_index())

print("\nVALIDATION TIMING DISTRIBUTION")
print(y_val.value_counts().sort_index())

# ==================================================
# CANDIDATE MODELS
# ==================================================

models = {

    "Random Forest Timing V3":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

    "Extra Trees Timing V3":
        ExtraTreesClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
}

# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate_timing(actual, predicted):

    actual = np.asarray(actual)

    predicted = np.asarray(predicted)

    errors = np.abs(actual - predicted)

    return {

        "exact_timing_accuracy":
            accuracy_score(actual, predicted),

        "within_one_hour_accuracy":
            np.mean(errors <= 1),

        "timing_mae":
            mean_absolute_error(
                actual, predicted
            )
    }

# ==================================================
# TRAIN AND VALIDATE
# ==================================================

records = []

trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    trained_models[name] = model

    probabilities = model.predict_proba(X_val)

    # Method 1: Most likely fault hour
    mode_prediction = model.predict(X_val)

    # Method 2: Probability-weighted median hour
    cumulative = np.cumsum(
        probabilities, axis=1
    )

    median_indices = (
        cumulative >= 0.5
    ).argmax(axis=1)

    median_prediction = model.classes_[
        median_indices
    ]

    predictions = {

        "Most Likely Hour": mode_prediction,

        "Median Hour": median_prediction
    }

    for method, predicted in predictions.items():

        metrics = evaluate_timing(
            y_val, predicted
        )

        records.append({

            "model": name,

            "method": method,

            **metrics
        })

        print("\nPrediction method:", method)

        print(
            "Exact timing accuracy:",
            f"{metrics['exact_timing_accuracy'] * 100:.2f}%"
        )

        print(
            "Within one hour:",
            f"{metrics['within_one_hour_accuracy'] * 100:.2f}%"
        )

        print(
            "Timing MAE:",
            f"{metrics['timing_mae']:.3f} hours"
        )

# ==================================================
# SELECT BEST MODEL
# ==================================================

comparison = pd.DataFrame(records)

comparison = comparison.sort_values(

    [
        "within_one_hour_accuracy",
        "timing_mae",
        "exact_timing_accuracy"
    ],

    ascending=[False, True, False]

).reset_index(drop=True)

best = comparison.iloc[0]

best_name = best["model"]

best_method = best["method"]

best_model = trained_models[best_name]

print("\nBEST TIMING MODEL")
print("=" * 50)

print(best.to_string())

# ==================================================
# FINAL TIMING PREDICTION FUNCTION
# ==================================================

def predict_timing(model, X, method):

    probabilities = model.predict_proba(X)

    if method == "Median Hour":

        cumulative = np.cumsum(
            probabilities, axis=1
        )

        indices = (
            cumulative >= 0.5
        ).argmax(axis=1)

        predicted = model.classes_[indices]

    else:

        predicted = model.predict(X)

    return predicted, probabilities


predicted, probabilities = predict_timing(
    best_model,
    X_val,
    best_method
)

# ==================================================
# SAVE VALIDATION PREDICTIONS
# ==================================================

results = val_cases[KEYS].copy()

results["actual_timing"] = y_val.to_numpy()

results["predicted_timing"] = predicted

results["absolute_error"] = np.abs(

    results["actual_timing"]
    - results["predicted_timing"]

)

results["within_one_hour"] = (

    results["absolute_error"] <= 1

).astype(int)

# ==================================================
# SAVE TIMING ESTIMATES FOR ALL VALIDATION ROWS
# ==================================================

# These estimates must later be gated by GNN warnings.
# They do not indicate that a cascade will occur.

all_predicted, all_probabilities = predict_timing(

    best_model,

    validation[features],

    best_method
)

all_results = validation[KEYS].copy()

all_results["actual_timing"] = validation[
    TARGET
].to_numpy()

all_results["conditional_predicted_timing"] = (
    all_predicted
)

for hour in range(1, 5):

    if hour in best_model.classes_:

        index = np.where(
            best_model.classes_ == hour
        )[0][0]

        all_results[f"timing_score_{hour}h"] = (
            all_probabilities[:, index]
        )

    else:

        all_results[f"timing_score_{hour}h"] = 0.0

# ==================================================
# SAVE MODEL AND RESULTS
# ==================================================

joblib.dump(

    {
        "model": best_model,
        "features": features,
        "method": best_method,
        "model_name": best_name
    },

    f"{OUTPUT_DIR}/fault_timing_v3_model.pkl"
)

comparison.to_csv(

    f"{OUTPUT_DIR}/fault_timing_v3_comparison.csv",

    index=False
)

results.to_csv(

    f"{OUTPUT_DIR}/fault_timing_v3_predictions.csv",

    index=False
)

all_results.to_csv(

    f"{OUTPUT_DIR}/fault_timing_v3_all_validation.csv",

    index=False
)

# ==================================================
# GRAPH 1: MODEL COMPARISON
# ==================================================

plot_data = comparison.copy()

plot_data["configuration"] = (

    plot_data["model"]

    + "\n"

    + plot_data["method"]
)

plot_data["Exact Timing"] = (

    plot_data["exact_timing_accuracy"] * 100
)

plot_data["Within One Hour"] = (

    plot_data["within_one_hour_accuracy"] * 100
)

ax = plot_data.set_index("configuration")[

    ["Exact Timing", "Within One Hour"]

].plot(

    kind="bar",

    figsize=(12, 7)
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f%%"
    )

plt.ylabel("Accuracy (%)")

plt.title(
    "Fault Timing V3 - Validation Comparison"
)

plt.ylim(0, 110)

plt.xticks(rotation=15)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    f"{OUTPUT_DIR}/fault_timing_v3_comparison.png",

    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRIX
# ==================================================

labels = [1, 2, 3, 4]

cm = confusion_matrix(

    y_val,

    predicted,

    labels=labels
)

fig, ax = plt.subplots(figsize=(8, 7))

ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "1 Hour",
        "2 Hours",
        "3 Hours",
        "4 Hours"
    ]

).plot(

    ax=ax,

    cmap="Blues"
)

ax.set_title(
    "Fault Timing V3 - Conditional Validation"
)

plt.tight_layout()

plt.savefig(

    f"{OUTPUT_DIR}/fault_timing_v3_confusion.png",

    dpi=300
)

# ==================================================
# GRAPH 3: TIMING ERROR DISTRIBUTION
# ==================================================

error_counts = results[

    "absolute_error"

].value_counts().reindex(

    [0, 1, 2, 3],

    fill_value=0
)

plt.figure(figsize=(8, 6))

bars = plt.bar(

    ["0 Hours", "1 Hour", "2 Hours", "3 Hours"],

    error_counts.values
)

plt.bar_label(bars)

plt.xlabel("Absolute Timing Error")

plt.ylabel("Number of Cascade Cases")

plt.title(
    "Fault Timing V3 - Error Distribution"
)

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(

    f"{OUTPUT_DIR}/fault_timing_v3_errors.png",

    dpi=300
)

# ==================================================
# GRAPH 4: FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({

    "feature": features,

    "importance": best_model.feature_importances_

}).sort_values(

    "importance",

    ascending=False
)

importance.to_csv(

    f"{OUTPUT_DIR}/fault_timing_v3_importance.csv",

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
    "Fault Timing V3 - Top 15 Features"
)

plt.tight_layout()

plt.savefig(

    f"{OUTPUT_DIR}/fault_timing_v3_importance.png",

    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nFINAL TIMING VALIDATION RESULTS")
print("=" * 50)

print("Selected model:", best_name)

print("Selected method:", best_method)

print("Validation cascade cases:", len(val_cases))

print(
    "Exact timing accuracy:",
    f"{best['exact_timing_accuracy'] * 100:.2f}%"
)

print(
    "Within one hour accuracy:",
    f"{best['within_one_hour_accuracy'] * 100:.2f}%"
)

print(
    "Timing MAE:",
    f"{best['timing_mae']:.3f} hours"
)

print("\nAll V3 timing results saved successfully.")

print("Output folder:", OUTPUT_DIR)

print("Original V2 models remain unchanged.")

print("Test observations were not used for evaluation.")

print("\nFAULT TIMING V3 TRAINING COMPLETED!")

plt.show()
