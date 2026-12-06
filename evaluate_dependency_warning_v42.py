import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("experiments/v42")

OUT = ROOT / "dependency_warning"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - DEPENDENCY WARNING")
print("=" * 60)

# Load validation predictions
pred = pd.read_csv(
    ROOT / "validation_predictions"
    / "validation_predictions.csv"
)

with open("data/v42/temporal/config.json") as f:
    config = json.load(f)

validation_ids = set(
    config["split_ids"]["validation"]
)

assert set(pred["scenario_id"]) == validation_ids

current_cols = [
    c for c in pred.columns
    if c.startswith("current_predicted_")
]

future_cols = [
    c for c in pred.columns
    if c.startswith("future_predicted_")
]

assert len(current_cols) == 6
assert len(future_cols) == 6

pred["current_warning"] = (
    pred[current_cols].max(axis=1)
)

pred["future_warning"] = (
    pred[future_cols].max(axis=1)
)

pred = pred[
    [
        "scenario_id",
        "hour",
        "service",
        "current_warning",
        "future_warning"
    ]
]

assert not pred.duplicated(
    ["scenario_id", "hour", "service"]
).any()

# Load validation payloads only
columns = [
    "scenario_id",
    "payload_id",
    "source",
    "destination",
    "sent_hour",
    "arrival_hour",
    "unsafe_payload",
    "post_recovery_arrival"
]

parts = []

for chunk in pd.read_csv(
    "data/v42/guard_payload_events.csv",
    usecols=columns,
    chunksize=100000
):
    parts.append(
        chunk[
            chunk["scenario_id"].isin(validation_ids)
        ].copy()
    )

df = pd.concat(parts, ignore_index=True)

assert not df.duplicated(
    ["scenario_id", "payload_id"]
).any()

# Match source predictions at sending hour
source = pred.rename(
    columns={
        "hour": "sent_hour",
        "service": "source",
        "current_warning": "source_current",
        "future_warning": "source_future"
    }
)

df = df.merge(
    source,
    on=["scenario_id", "sent_hour", "source"],
    how="left",
    validate="many_to_one"
)

# Match destination predictions at sending hour
destination = pred.rename(
    columns={
        "hour": "sent_hour",
        "service": "destination",
        "current_warning": "destination_current",
        "future_warning": "destination_future"
    }
)

df = df.merge(
    destination,
    on=["scenario_id", "sent_hour", "destination"],
    how="left",
    validate="many_to_one"
)

df["source_available"] = (
    df["source_current"].notna()
)

df["destination_available"] = (
    df["destination_future"].notna()
)

warning_cols = [
    "source_current",
    "source_future",
    "destination_current",
    "destination_future"
]

df[warning_cols] = (
    df[warning_cols].fillna(0).astype(int)
)

# Define warning strategies
strategies = {
    "source_current": (
        df["source_current"] == 1
    ),
    "source_future": (
        df["source_future"] == 1
    ),
    "destination_future": (
        df["destination_future"] == 1
    ),
    "combined_warning": (
        (df["source_current"] == 1)
        | (df["source_future"] == 1)
        | (df["destination_future"] == 1)
    )
}

unsafe = df["unsafe_payload"] == 1
safe = ~unsafe

post_recovery = (
    unsafe
    & (df["post_recovery_arrival"] == 1)
)

lead_time = (
    df["arrival_hour"] - df["sent_hour"]
)

assert (lead_time > 0).all()


def pct(a, b):
    return 100 * a / b if b else 0.0


results = []

for name, warning in strategies.items():

    tp = int((warning & unsafe).sum())
    fp = int((warning & safe).sum())
    fn = int((~warning & unsafe).sum())

    precision = pct(tp, tp + fp)
    recall = pct(tp, tp + fn)

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    results.append({
        "strategy": name,
        "total_warnings": int(warning.sum()),
        "unsafe_warned": tp,
        "safe_warned": fp,
        "unsafe_missed": fn,
        "precision_pct": precision,
        "coverage_pct": recall,
        "f1_pct": f1,
        "safe_warning_rate_pct": pct(
            fp, safe.sum()
        ),
        "post_recovery_warned": int(
            (warning & post_recovery).sum()
        ),
        "post_recovery_coverage_pct": pct(
            (warning & post_recovery).sum(),
            post_recovery.sum()
        ),
        "mean_advance_hours": (
            float(lead_time[warning & unsafe].mean())
            if tp else np.nan
        )
    })

    df["warning_" + name] = warning.astype(int)

summary = pd.DataFrame(results)

summary.to_csv(
    OUT / "warning_comparison.csv",
    index=False
)

df.to_csv(
    OUT / "validation_warning_predictions.csv",
    index=False
)

print("\nDEPENDENCY WARNING COMPARISON")

print(
    summary[
        [
            "strategy",
            "unsafe_warned",
            "safe_warned",
            "precision_pct",
            "coverage_pct",
            "f1_pct"
        ]
    ].round(4).to_string(index=False)
)

print("\nPOST-RECOVERY WARNING RESULTS")

print(
    summary[
        [
            "strategy",
            "post_recovery_warned",
            "post_recovery_coverage_pct",
            "mean_advance_hours"
        ]
    ].round(4).to_string(index=False)
)

print("\nFINAL VERIFICATION")
print("Total payloads:", len(df))
print("Validation scenarios:", df["scenario_id"].nunique())
print("Source coverage:", df["source_available"].mean())
print("Destination coverage:", df["destination_available"].mean())
print("Predictions matched at sending hour: YES")
print("Ground truth used for evaluation only: YES")
print("Model retraining: NO")
print("Test payloads evaluated: NO")
print("Original models unchanged")
print("Original datasets unchanged")
print("Results saved in:", OUT)

print("\nDEPENDENCY WARNING EVALUATION COMPLETED")