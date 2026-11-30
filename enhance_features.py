
import pandas as pd

METRICS = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "cost_usd"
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


def enhance_features(df):

    df = df.sort_values(
        ["scenario_id", "service", "hour"]
    ).copy()

    groups = df.groupby(
        ["scenario_id", "service"]
    )

    for metric in METRICS:

        df[f"{metric}_lag1"] = (
            groups[metric].shift(1)
        ).fillna(df[metric])

        df[f"{metric}_change"] = (
            df[metric] - df[f"{metric}_lag1"]
        )

        df[f"{metric}_rolling_mean"] = (
            groups[metric].transform(
                lambda x: x.rolling(
                    3, min_periods=1
                ).mean()
            )
        )

        df[f"{metric}_rolling_std"] = (
            groups[metric].transform(
                lambda x: x.rolling(
                    3, min_periods=1
                ).std()
            )
        ).fillna(0)

    for metric in METRICS:

        pivot = df.pivot(
            index=["scenario_id", "hour"],
            columns="service",
            values=metric
        )

        df[f"upstream_{metric}_max"] = 0.0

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

            df.loc[
                mask,
                f"upstream_{metric}_max"
            ] = upstream_values.reindex(
                keys
            ).fillna(0).to_numpy()

    return df


train = pd.read_csv("data/train_data.csv")
test = pd.read_csv("data/test_data.csv")

print("Original training shape:", train.shape)
print("Original testing shape:", test.shape)

train_enhanced = enhance_features(train)
test_enhanced = enhance_features(test)

train_enhanced.to_csv(
    "data/train_enhanced.csv",
    index=False
)

test_enhanced.to_csv(
    "data/test_enhanced.csv",
    index=False
)

new_features = [
    col for col in train_enhanced.columns
    if col not in train.columns
]

print("\nFEATURE ENGINEERING COMPLETED")

for feature in new_features:
    print("-", feature)

print("\nTotal new features:", len(new_features))
print("Enhanced training shape:", train_enhanced.shape)
print("Enhanced testing shape:", test_enhanced.shape)

print("\nTraining and testing datasets saved successfully.")
