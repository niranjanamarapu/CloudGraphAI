from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    classification_report,
    confusion_matrix
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")
OUT = Path("experiments/v42/fault_timing")

OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

config = json.loads(
    (DATA / "config.json").read_text(encoding="utf-8-sig")
)

SERVICES = config["services"]
DEFECTS = config["defects"]
WINDOW = config["window"]

edges = np.load(DATA / "edge_index.npy")

print("=" * 65)
print("CLOUDGRAPH AI V4.2 - FAULT TIMING ESTIMATION")
print("=" * 65)

# =====================================================
# 2. BUILD TIMING FEATURES
# =====================================================

def build_features(x, scenario, anchor, node, defect):

    history = x[
        scenario,
        anchor:anchor + WINDOW,
        node,
        :
    ]

    latest = history[-1]
    mean = history.mean(axis=0)
    std = history.std(axis=0)
    change = history[-1] - history[0]
    recent_change = history[-1] - history[-2]

    upstream = edges[0, edges[1] == node]

    if len(upstream) > 0:

        upstream_history = x[
            scenario,
            anchor:anchor + WINDOW,
            :,
            :
        ][:, upstream, :]

        upstream_latest = (
            upstream_history[-1].max(axis=0)
        )

        upstream_mean = (
            upstream_history.mean(axis=(0, 1))
        )

        upstream_std = (
            upstream_history.std(axis=(0, 1))
        )

        upstream_change = (
            upstream_history[-1].max(axis=0)
            - upstream_history[0].max(axis=0)
        )

    else:

        upstream_latest = np.zeros(x.shape[-1])
        upstream_mean = np.zeros(x.shape[-1])
        upstream_std = np.zeros(x.shape[-1])
        upstream_change = np.zeros(x.shape[-1])

    service_identity = np.eye(len(SERVICES))[node]

    defect_identity = np.eye(len(DEFECTS))[defect]

    features = np.concatenate([

        latest,
        mean,
        std,
        change,
        recent_change,

        upstream_latest,
        upstream_mean,
        upstream_std,
        upstream_change,

        service_identity,
        defect_identity

    ])

    return features.astype(np.float32)


# =====================================================
# 3. PREPARE POSITIVE TIMING SAMPLES
# =====================================================

def prepare(split):

    print(f"\nPreparing {split.upper()} dataset")

    with np.load(DATA / f"{split}.npz") as data:

        x = data["x"]
        timing = data["timing"]
        future = data["future_cascade"]
        scenario_ids = data["scenario_ids"]

    assert np.isin(timing, [-1, 1, 2, 3, 4]).all()

    assert np.array_equal(
        timing > 0,
        future == 1
    )

    indices = np.argwhere(timing > 0)

    features = []
    targets = []

    for scenario, anchor, node, defect in indices:

        features.append(
            build_features(
                x,
                scenario,
                anchor,
                node,
                defect
            )
        )

        targets.append(
            timing[scenario, anchor, node, defect]
        )

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(targets, dtype=int)

    assert np.isfinite(X).all()

    print("Scenarios:", len(scenario_ids))
    print("Positive timing samples:", len(y))
    print("Input features:", X.shape[1])

    print(
        "Timing distribution:",
        dict(zip(*np.unique(y, return_counts=True)))
    )

    return X, y, scenario_ids


X_train, y_train, train_ids = prepare("train")

X_val, y_val, val_ids = prepare("validation")

assert not set(train_ids).intersection(val_ids)

# =====================================================
# 4. TRAIN RANDOM FOREST
# =====================================================

model = RandomForestClassifier(

    n_estimators=200,
    max_depth=14,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    random_state=SEED,
    n_jobs=-1,
    verbose=1

)

print("\nTRAINING TIMING MODEL")

model.fit(X_train, y_train)

print("\nTRAINING COMPLETED")

# =====================================================
# 5. VALIDATION
# =====================================================

predictions = model.predict(X_val)

errors = np.abs(y_val - predictions)

exact_accuracy = accuracy_score(
    y_val,
    predictions
)

within_one_hour = np.mean(errors <= 1)

mae = mean_absolute_error(
    y_val,
    predictions
)

# Training-only constant baseline

baseline_hour = int(np.median(y_train))

baseline_predictions = np.full_like(
    y_val,
    baseline_hour
)

baseline_mae = mean_absolute_error(
    y_val,
    baseline_predictions
)

baseline_exact = accuracy_score(
    y_val,
    baseline_predictions
)

baseline_within_one = np.mean(
    np.abs(y_val - baseline_predictions) <= 1
)

print("\n" + "=" * 65)
print("FAULT TIMING VALIDATION RESULTS")
print("=" * 65)

print(f"Exact timing accuracy: {exact_accuracy:.4%}")

print(
    f"Within 1 hour accuracy: "
    f"{within_one_hour:.4%}"
)

print(f"Timing MAE: {mae:.4f} hours")

print("\nBASELINE COMPARISON")

print("Constant baseline hour:", baseline_hour)

print(f"Baseline MAE: {baseline_mae:.4f} hours")

print(f"Baseline exact accuracy: {baseline_exact:.4%}")

print(f"Baseline within 1 hour: {baseline_within_one:.4%}")

if baseline_mae > 0:

    improvement = (
        (baseline_mae - mae)
        / baseline_mae
    ) * 100

    print(f"MAE improvement: {improvement:.2f}%")

else:

    improvement = None

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_val,
        predictions,
        labels=[1, 2, 3, 4],
        zero_division=0
    )
)

matrix = confusion_matrix(
    y_val,
    predictions,
    labels=[1, 2, 3, 4]
)

print("\nCONFUSION MATRIX")
print(matrix)

# =====================================================
# 6. DEFECT-SPECIFIC TIMING PERFORMANCE
# =====================================================

with np.load(DATA / "validation.npz") as data:

    validation_indices = np.argwhere(
        data["timing"] > 0
    )

rows = []

for i, defect in enumerate(DEFECTS):

    mask = validation_indices[:, 3] == i

    if not mask.any():
        continue

    rows.append({

        "defect": defect,

        "samples": int(mask.sum()),

        "exact_accuracy": float(
            accuracy_score(
                y_val[mask],
                predictions[mask]
            )
        ),

        "within_one_hour": float(
            np.mean(errors[mask] <= 1)
        ),

        "mae_hours": float(
            errors[mask].mean()
        )

    })

table = pd.DataFrame(rows)

print("\nDEFECT-SPECIFIC TIMING RESULTS")

print(
    table.round(4).to_string(index=False)
)

# =====================================================
# 7. SAVE MODEL AND RESULTS
# =====================================================

joblib.dump(
    model,
    OUT / "fault_timing_model.pkl",
    compress=3
)

table.to_csv(
    OUT / "defect_timing_metrics.csv",
    index=False
)

pd.DataFrame(

    matrix,

    index=[1, 2, 3, 4],

    columns=[1, 2, 3, 4]

).to_csv(
    OUT / "timing_confusion_matrix.csv"
)

summary = {

    "model": "RandomForestClassifier",

    "input_features": int(X_train.shape[1]),

    "training_samples": int(len(y_train)),

    "validation_samples": int(len(y_val)),

    "exact_accuracy": float(exact_accuracy),

    "within_one_hour": float(within_one_hour),

    "mae_hours": float(mae),

    "baseline_hour": baseline_hour,

    "baseline_mae": float(baseline_mae),

    "baseline_exact_accuracy": float(baseline_exact),

    "baseline_within_one_hour": float(baseline_within_one),

    "mae_improvement_pct": improvement,

    "window": WINDOW,

    "services": SERVICES,

    "defects": DEFECTS,

    "raw_features": config["features"],

    "test_accessed": False

}

(OUT / "timing_summary.json").write_text(
    json.dumps(summary, indent=4)
)

print("\n" + "=" * 65)
print("FAULT TIMING MODEL TRAINING COMPLETED")
print("=" * 65)

print("Original GATv2 + GRU model unchanged")
print("Original datasets unchanged")
print("Test dataset not accessed")
print("Results saved in:", OUT)