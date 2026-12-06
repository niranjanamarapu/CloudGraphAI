
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")
OUT = Path("experiments/v42/predictability_audit")

OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (DATA / "config.json").read_text()
)

FEATURES = config["features"]
DEFECTS = config["defects"]
SERVICES = config["services"]

WINDOW = config["window"]
SEED = config["seed"]

EDGES = np.load(DATA / "edge_index.npy")

print("=" * 65)
print("CLOUDGRAPH AI V4.2 - PREDICTABILITY AUDIT")
print("=" * 65)


# =====================================================
# 2. LOAD AND ALIGN DATA
# =====================================================

def load_split(split):

    with np.load(DATA / f"{split}.npz") as d:

        x = d["x"]
        current = d["current_defects"]
        future = d["future_cascade"]
        anchors = d["anchor_hours"]
        scenario_ids = d["scenario_ids"]

    assert x.shape[-1] == len(FEATURES)
    assert current.shape == future.shape
    assert future.shape[1] == len(anchors)

    anchors = anchors.astype(int)

    assert anchors.min() >= WINDOW - 1
    assert anchors.max() < x.shape[1]

    assert np.isin(future, [0, 1]).all()
    assert np.isin(current, [0, 1]).all()

    latest = x[:, anchors]

    previous = x[:, anchors - 1]

    change = latest - previous

    history = np.stack(
        [
            x[:, anchors - offset]
            for offset in range(WINDOW)
        ],
        axis=2
    )

    historical_mean = history.mean(axis=2)
    historical_std = history.std(axis=2)

    historical_change = (
        latest - x[:, anchors - WINDOW + 1]
    )

    print(
        split.upper(),
        "| Scenarios:", len(scenario_ids),
        "| Anchor range:",
        anchors.min(), "-", anchors.max()
    )

    return {
        "latest": latest,
        "change": change,
        "historical_mean": historical_mean,
        "historical_std": historical_std,
        "historical_change": historical_change,
        "current": current,
        "future": future,
        "scenario_ids": scenario_ids
    }


train = load_split("train")
validation = load_split("validation")

assert len(
    set(train["scenario_ids"])
    & set(validation["scenario_ids"])
) == 0

print("Scenario overlap: 0")


# =====================================================
# 3. UPSTREAM DEPENDENCY FEATURES
# =====================================================

def upstream_features(values):

    result = np.zeros_like(
        values,
        dtype=np.float32
    )

    for destination in range(len(SERVICES)):

        sources = EDGES[
            0,
            EDGES[1] == destination
        ]

        sources = np.unique(
            sources[sources != destination]
        )

        if len(sources) > 0:

            result[:, :, destination] = (
                values[:, :, sources].mean(axis=2)
            )

    return result


# =====================================================
# 4. PREPARE FEATURE GROUPS
# =====================================================

def prepare_groups(data):

    latest = data["latest"]

    identity = np.broadcast_to(
        np.eye(
            len(SERVICES),
            dtype=np.float32
        )[None, None],
        (*latest.shape[:-1], len(SERVICES))
    )

    historical = np.concatenate(
        [
            latest,
            data["change"],
            data["historical_mean"],
            data["historical_std"],
            data["historical_change"],
            identity
        ],
        axis=-1
    )

    dependency = np.concatenate(
        [
            historical,
            upstream_features(latest),
            upstream_features(data["change"]),
            upstream_features(
                data["historical_mean"]
            )
        ],
        axis=-1
    )

    oracle = np.concatenate(
        [
            dependency,
            data["current"],
            upstream_features(data["current"])
        ],
        axis=-1
    )

    groups = {
        "current_metrics": np.concatenate(
            [latest, identity],
            axis=-1
        ),
        "historical_metrics": historical,
        "dependency_metrics": dependency,
        "oracle_current_defects": oracle
    }

    return {
        name: values.reshape(
            -1, values.shape[-1]
        ).astype(np.float32)

        for name, values in groups.items()
    }


X_train = prepare_groups(train)
X_val = prepare_groups(validation)

Y_train = train["future"].reshape(
    -1, len(DEFECTS)
)

Y_val = validation["future"].reshape(
    -1, len(DEFECTS)
)


# =====================================================
# 5. INDIVIDUAL FEATURE PREDICTABILITY
# =====================================================

print("\nINDIVIDUAL FEATURE PREDICTABILITY")

feature_rows = []

for i, defect in enumerate(DEFECTS):

    y_train = Y_train[:, i]
    y_val = Y_val[:, i]

    prevalence = y_val.mean()

    for group in [
        "latest",
        "change",
        "historical_mean",
        "historical_std",
        "historical_change"
    ]:

        for j, feature in enumerate(FEATURES):

            a = train[group][..., j].reshape(-1)
            b = validation[group][..., j].reshape(-1)

            # Choose feature direction on training only.

            positive_ap = average_precision_score(
                y_train, a
            )

            negative_ap = average_precision_score(
                y_train, -a
            )

            direction = (
                1 if positive_ap >= negative_ap
                else -1
            )

            ap = average_precision_score(
                y_val,
                direction * b
            )

            feature_rows.append({
                "defect": defect,
                "feature": f"{group}_{feature}",
                "direction": direction,
                "validation_ap": ap,
                "prevalence": prevalence,
                "ap_lift": ap / max(prevalence, 1e-12)
            })

feature_results = pd.DataFrame(feature_rows)

feature_results.to_csv(
    OUT / "feature_predictability.csv",
    index=False
)

for defect in DEFECTS:

    print("\nDEFECT:", defect)

    top = feature_results[
        feature_results["defect"] == defect
    ].nlargest(5, "validation_ap")

    print(
        top[[
            "feature",
            "validation_ap",
            "ap_lift"
        ]].round(4).to_string(index=False)
    )


# =====================================================
# 6. DIAGNOSTIC ML PROBES
# =====================================================

print("\n" + "=" * 65)
print("FEATURE GROUP PREDICTABILITY")
print("=" * 65)

rows = []

for group in X_train:

    print("\nFEATURE GROUP:", group)
    print("Input dimensions:", X_train[group].shape[1])

    for i, defect in enumerate(DEFECTS):

        y_train = Y_train[:, i]
        y_val = Y_val[:, i]

        # Small diagnostic model.
        # Existing neural networks remain unchanged.

        model = HistGradientBoostingClassifier(
            max_iter=60,
            max_leaf_nodes=15,
            learning_rate=0.1,
            l2_regularization=2.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=SEED
        )

        model.fit(
            X_train[group],
            y_train
        )

        scores = model.predict_proba(
            X_val[group]
        )[:, 1]

        ap = average_precision_score(
            y_val,
            scores
        )

        prevalence = y_val.mean()

        rows.append({
            "feature_group": group,
            "defect": defect,
            "features": X_train[group].shape[1],
            "validation_ap": ap,
            "random_baseline_ap": prevalence,
            "ap_lift": ap / max(prevalence, 1e-12)
        })

        print(
            f"{defect:25s} "
            f"| AP: {ap:.4f} "
            f"| Lift: "
            f"{ap / max(prevalence, 1e-12):.2f}x"
        )


# =====================================================
# 7. CURRENT DEFECT VS FUTURE CASCADE
# =====================================================

print("\nCURRENT DEFECT SIGNAL ANALYSIS")

signal_rows = []

upstream_current = upstream_features(
    validation["current"]
)

for i, defect in enumerate(DEFECTS):

    future = validation["future"][..., i] == 1

    current = validation["current"][..., i] == 1

    upstream = upstream_current[..., i] > 0

    positives = int(future.sum())

    local_signal = int(
        (future & current).sum()
    )

    upstream_signal = int(
        (future & upstream).sum()
    )

    no_matching_signal = int(
        (future & ~current & ~upstream).sum()
    )

    signal_rows.append({
        "defect": defect,
        "future_positive_count": positives,
        "current_local_signal": local_signal,
        "current_upstream_signal": upstream_signal,
        "no_matching_current_signal":
            no_matching_signal,
        "no_matching_signal_pct":
            100 * no_matching_signal
            / max(positives, 1)
    })

signals = pd.DataFrame(signal_rows)

signals.to_csv(
    OUT / "current_defect_signals.csv",
    index=False
)

print(
    signals.round(3).to_string(index=False)
)


# =====================================================
# 8. FINAL COMPARISON
# =====================================================

results = pd.DataFrame(rows)

results.to_csv(
    OUT / "feature_group_results.csv",
    index=False
)

comparison = results.pivot(
    index="defect",
    columns="feature_group",
    values="validation_ap"
)

comparison.to_csv(
    OUT / "defect_comparison.csv"
)

summary = results.groupby(
    "feature_group"
)["validation_ap"].mean()

summary.to_csv(
    OUT / "summary.csv",
    header=["macro_ap"]
)

print("\n" + "=" * 65)
print("FINAL PREDICTABILITY AUDIT")
print("=" * 65)

print("\nDEFECT-WISE AVERAGE PRECISION")

print(comparison.round(4).to_string())

print("\nOVERALL MACRO AVERAGE PRECISION")

print(
    summary.sort_values(
        ascending=False
    ).round(4).to_string()
)

print("\nExisting neural networks unchanged")
print("Original datasets unchanged")
print("Test dataset not accessed")
print("Oracle features used for diagnosis only")
print("Results saved in:", OUT)

print("\nPREDICTABILITY AUDIT COMPLETED")

