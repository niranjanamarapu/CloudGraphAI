
import os
import pandas as pd
import numpy as np
import joblib

# ==================================================
# CONFIGURATION
# ==================================================

OUTPUT_DIR = "experiments/independent_test"

METRICS = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==================================================
# LOAD ORIGINAL TRAINING FEATURE CONFIGURATION
# ==================================================

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

expected_features = list(config["features"])

baselines = config["baselines"]

SERVICES = config["services"]

UPSTREAM = config["upstream"]

print("Original feature configuration loaded.")

print("Expected features:", len(expected_features))

print("\nOriginal training baselines:")

print(baselines)

# ==================================================
# LOAD INDEPENDENT DATASET
# ==================================================

test = pd.read_csv(
    f"{OUTPUT_DIR}/processed_test.csv",
    keep_default_na=False
)

print("\nIndependent records:", len(test))

assert len(test) == 44000

# ==================================================
# FEATURE ENGINEERING
# ==================================================

def enhance_features(df):

    df = df.sort_values(
        ["scenario_id", "service", "hour"]
    ).reset_index(drop=True).copy()

    groups = df.groupby(
        ["scenario_id", "service"]
    )

    features = METRICS.copy()

    # ==============================================
    # TEMPORAL FEATURES
    # ==============================================

    for metric in METRICS:

        lag = f"{metric}_lag1"
        change = f"{metric}_change"
        mean = f"{metric}_rolling_mean"
        std = f"{metric}_rolling_std"

        df[lag] = (
            groups[metric].shift(1)
        ).fillna(df[metric])

        df[change] = (
            df[metric] - df[lag]
        )

        df[mean] = (
            groups[metric].transform(
                lambda x: x.rolling(
                    3, min_periods=1
                ).mean()
            )
        )

        df[std] = (
            groups[metric].transform(
                lambda x: x.rolling(
                    3, min_periods=1
                ).std()
            )
        ).fillna(0)

        features.extend([
            lag, change, mean, std
        ])

    # ==============================================
    # UPSTREAM DEPENDENCY FEATURES
    # ==============================================

    for metric in METRICS:

        sources = {

            f"upstream_{metric}_max":
                metric,

            f"upstream_{metric}_change":
                f"{metric}_change",

            f"upstream_{metric}_rolling_mean":
                f"{metric}_rolling_mean"
        }

        for output, source in sources.items():

            pivot = df.pivot(
                index=["scenario_id", "hour"],
                columns="service",
                values=source
            )

            df[output] = 0.0

            for service, parents in UPSTREAM.items():

                if not parents:
                    continue

                upstream_values = (
                    pivot[parents].max(axis=1)
                )

                mask = df["service"] == service

                keys = pd.MultiIndex.from_frame(
                    df.loc[
                        mask,
                        ["scenario_id", "hour"]
                    ]
                )

                df.loc[mask, output] = (
                    upstream_values.reindex(keys)
                    .to_numpy()
                )

            features.append(output)

    # ==============================================
    # RELATIVE RESOURCE UTILIZATION
    # ==============================================

    for metric in METRICS:

        column = f"{metric}_relative"

        # Use original training baselines only

        normal_value = df["service"].map(
            baselines[metric]
        )

        df[column] = (
            df[metric] /
            normal_value.clip(lower=0.001)
        )

        features.append(column)

    # ==============================================
    # SERVICE IDENTITY FEATURES
    # ==============================================

    for service in SERVICES:

        column = f"service_{service}"

        df[column] = (
            df["service"] == service
        ).astype(int)

        features.append(column)

    # ==============================================
    # FEATURE QUALITY VALIDATION
    # ==============================================

    if not np.isfinite(
        df[features].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Invalid feature values detected"
        )

    return df, features


# ==================================================
# PROCESS INDEPENDENT DATASET
# ==================================================

test_enhanced, features = enhance_features(
    test
)

# ==================================================
# VERIFY FEATURE COMPATIBILITY
# ==================================================

assert len(features) == 41

assert features == expected_features, (
    "Feature names or order do not match training!"
)

assert len(test_enhanced) == len(test)

assert not test_enhanced.duplicated(
    ["scenario_id", "hour", "service"]
).any()

print("\nFeature compatibility verified.")

# ==================================================
# CHECK FOR TARGET LEAKAGE
# ==================================================

for feature in features:

    forbidden = [
        "anomaly",
        "root_cause",
        "cascade_fault",
        "future",
        "next_",
        "fault_timing",
        "fault_parent",
        "fault_type",
        "scenario_id"
    ]

    if any(
        word in feature.lower()
        for word in forbidden
    ):

        raise ValueError(
            f"Potential label leakage: {feature}"
        )

print("Feature-name leakage check passed.")

# ==================================================
# SAVE ENHANCED DATASET
# ==================================================

test_enhanced.to_csv(

    f"{OUTPUT_DIR}/enhanced_test.csv",

    index=False
)

# Save a separate input-only dataset

input_columns = [
    "scenario_id",
    "hour",
    "service"
] + features

test_enhanced[input_columns].to_csv(

    f"{OUTPUT_DIR}/model_inputs.csv",

    index=False
)

# ==================================================
# DISPLAY FINAL RESULTS
# ==================================================

print("\n" + "=" * 55)

print("INDEPENDENT FEATURE ENGINEERING")

print("=" * 55)

print("\nSelected input features:")

for i, feature in enumerate(features, 1):

    print(f"{i}. {feature}")

print("\nTotal input features:", len(features))

print("Independent records:", len(test_enhanced))

print(
    "Independent scenarios:",
    test_enhanced["scenario_id"].nunique()
)

print("Feature order matches training: Yes")

print("Invalid features: None")

print("Original training baselines reused: Yes")

print("New baselines calculated: No")

print("New scaler fitted: No")

print("Models retrained: No")

print("Thresholds modified: No")

print("\nFiles saved:")

print(f"{OUTPUT_DIR}/enhanced_test.csv")

print(f"{OUTPUT_DIR}/model_inputs.csv")

print("\nINDEPENDENT FEATURE ENGINEERING COMPLETED!")
