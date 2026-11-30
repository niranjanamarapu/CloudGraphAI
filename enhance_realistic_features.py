
import pandas as pd
import numpy as np
import joblib

# ==================================================
# CONFIGURATION
# ==================================================

METRICS = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
]

SERVICES = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

UPSTREAM = {
    "Database": [],
    "Cache": [],
    "Storage": [],
    "Application_Server": [
        "Database", "Cache", "Storage"
    ],
    "API_Gateway": [
        "Application_Server"
    ]
}

# ==================================================
# LOAD VERSION 2 DATASETS
# ==================================================

train = pd.read_csv(
    "data/realistic_train.csv"
)

validation = pd.read_csv(
    "data/realistic_validation.csv"
)

test = pd.read_csv(
    "data/realistic_test.csv"
)

# ==================================================
# LEARN SERVICE BASELINES FROM TRAINING DATA
# ==================================================

baselines = (
    train.groupby("service")[METRICS]
    .median()
)

print("Training service baselines:")
print(baselines)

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
# PROCESS EACH DATASET SEPARATELY
# ==================================================

train_enhanced, features = enhance_features(
    train
)

val_enhanced, val_features = enhance_features(
    validation
)

test_enhanced, test_features = enhance_features(
    test
)

assert features == val_features
assert features == test_features

assert len(train_enhanced) == len(train)
assert len(val_enhanced) == len(validation)
assert len(test_enhanced) == len(test)

# ==================================================
# SAVE ENHANCED DATASETS
# ==================================================

train_enhanced.to_csv(
    "data/realistic_train_enhanced.csv",
    index=False
)

val_enhanced.to_csv(
    "data/realistic_validation_enhanced.csv",
    index=False
)

test_enhanced.to_csv(
    "data/realistic_test_enhanced.csv",
    index=False
)

# Save feature configuration for future inference

joblib.dump(
    {
        "features": features,
        "baselines": baselines,
        "services": SERVICES,
        "upstream": UPSTREAM
    },
    "data/realistic_feature_config.pkl"
)

# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\nVERSION 2 FEATURE ENGINEERING COMPLETED")
print("=" * 45)

print("\nSelected model input features:")

for i, feature in enumerate(features, 1):

    print(f"{i}. {feature}")

print("\nTotal input features:", len(features))

print(
    "Training records:",
    len(train_enhanced)
)

print(
    "Validation records:",
    len(val_enhanced)
)

print(
    "Testing records:",
    len(test_enhanced)
)

print("\nMissing or invalid features: None")

print("\nAll enhanced datasets saved successfully!")
