import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("experiments/v42")
OUT = ROOT / "final_protection"

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - FINAL PROTECTION EVALUATION")
print("=" * 60)

# 1. Load frozen test predictions

pred = pd.read_csv(
    ROOT / "test_evaluation" / "test_predictions.csv"
)

with open("data/v42/temporal/config.json") as f:
    config = json.load(f)

test_ids = set(config["split_ids"]["test"])
train_ids = set(config["split_ids"]["train"])
val_ids = set(config["split_ids"]["validation"])

assert len(test_ids) == 300
assert not test_ids.intersection(train_ids)
assert not test_ids.intersection(val_ids)
assert set(pred["scenario_id"]) == test_ids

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

# 2. Load held-out payloads

columns = [
    "scenario_id",
    "payload_id",
    "source",
    "destination",
    "sent_hour",
    "arrival_hour",
    "payload_valid",
    "response_time_ms",
    "status_code",
    "essential",
    "payload_age_at_arrival",
    "unsafe_payload",
    "post_recovery_arrival"
]

parts = []

for chunk in pd.read_csv(
    "data/v42/guard_payload_events.csv",
    usecols=columns,
    chunksize=100000
):

    selected = chunk[
        chunk["scenario_id"].isin(test_ids)
    ].copy()

    if not selected.empty:
        parts.append(selected)

df = pd.concat(parts, ignore_index=True)

assert set(df["scenario_id"]) == test_ids

assert not df.duplicated(
    ["scenario_id", "payload_id"]
).any()

print("Test payloads loaded:", len(df))

# 3. Match source predictions at sending hour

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

# 4. Match destination predictions at sending hour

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

df["ai_available"] = (
    df["source_current"].notna()
    & df["destination_future"].notna()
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

# 5. Frozen combined warning policy

warning = (
    (df["source_current"] == 1)
    | (df["source_future"] == 1)
    | (df["destination_future"] == 1)
)

df["early_warning"] = warning.astype(int)

# AI warnings are advisory only

df["advisory"] = np.where(
    warning,
    "PREPARE_FOR_POTENTIAL_DEFECT",
    "NORMAL_MONITORING"
)

# 6. Rule-based arrival-time protection

corrupted = df["payload_valid"] != 1
failed = df["status_code"] >= 500
slow = df["response_time_ms"] > 200
stale = df["payload_age_at_arrival"] > 3

hard_block = corrupted | failed | stale

quarantine = slow & ~hard_block

df["action"] = np.select(
    [hard_block, quarantine],
    ["BLOCK", "QUARANTINE"],
    default="ALLOW"
)

df["reason"] = ""

checks = [
    (corrupted, "CORRUPTED_PAYLOAD"),
    (failed, "SERVICE_FAILURE"),
    (slow, "HIGH_LATENCY"),
    (stale, "STALE_DATA")
]

for condition, reason in checks:
    df.loc[condition, "reason"] += reason + "|"

df["reason"] = df["reason"].str.rstrip("|")

df.loc[
    df["action"] == "ALLOW", "reason"
] = "PASSED_CHECKS"

# 7. Ground truth used for evaluation only

unsafe = df["unsafe_payload"] == 1
safe = ~unsafe

intercepted = df["action"] != "ALLOW"

post_recovery = (
    unsafe
    & (df["post_recovery_arrival"] == 1)
)

lead_time = df["arrival_hour"] - df["sent_hour"]

assert (lead_time > 0).all()

df["advance_warning_hours"] = np.where(
    warning, lead_time, 0
)


def pct(a, b):
    return float(100 * a / b) if b else 0.0


# 8. Warning performance

tp = int((warning & unsafe).sum())
fp = int((warning & safe).sum())
fn = int((~warning & unsafe).sum())

precision = pct(tp, tp + fp)
recall = pct(tp, tp + fn)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0.0
)

warning_summary = {
    "test_scenarios": len(test_ids),
    "total_payloads": len(df),
    "ai_availability_pct": pct(
        df["ai_available"].sum(), len(df)
    ),
    "total_warnings": int(warning.sum()),
    "unsafe_warned": tp,
    "safe_warned": fp,
    "unsafe_missed": fn,
    "warning_precision_pct": precision,
    "warning_coverage_pct": recall,
    "warning_f1_pct": f1,
    "safe_warning_rate_pct": pct(
        fp, safe.sum()
    ),
    "post_recovery_unsafe_total": int(
        post_recovery.sum()
    ),
    "post_recovery_unsafe_warned": int(
        (warning & post_recovery).sum()
    ),
    "post_recovery_warning_coverage_pct": pct(
        (warning & post_recovery).sum(),
        post_recovery.sum()
    ),
    "mean_advance_warning_hours": (
        float(lead_time[warning & unsafe].mean())
        if tp else None
    )
}

# 9. Protection performance

protection_summary = {
    "total_payloads": len(df),
    "unsafe_payloads": int(unsafe.sum()),
    "unsafe_intercepted": int(
        (unsafe & intercepted).sum()
    ),
    "unsafe_allowed": int(
        (unsafe & ~intercepted).sum()
    ),
    "safe_intercepted": int(
        (safe & intercepted).sum()
    ),
    "safe_allowed": int(
        (safe & ~intercepted).sum()
    ),
    "unsafe_interception_pct": pct(
        (unsafe & intercepted).sum(),
        unsafe.sum()
    ),
    "intervention_precision_pct": pct(
        (unsafe & intercepted).sum(),
        intercepted.sum()
    ),
    "safe_intervention_pct": pct(
        (safe & intercepted).sum(),
        safe.sum()
    ),
    "post_recovery_unsafe_total": int(
        post_recovery.sum()
    ),
    "post_recovery_unsafe_intercepted": int(
        (post_recovery & intercepted).sum()
    ),
    "post_recovery_interception_pct": pct(
        (post_recovery & intercepted).sum(),
        post_recovery.sum()
    )
}

# 10. Save final operational results

df.to_csv(
    OUT / "final_test_payload_decisions.csv",
    index=False
)

pd.DataFrame([warning_summary]).to_csv(
    OUT / "final_warning_metrics.csv",
    index=False
)

pd.DataFrame([protection_summary]).to_csv(
    OUT / "final_protection_metrics.csv",
    index=False
)

with open(OUT / "final_summary.json", "w") as f:
    json.dump(
        {
            "warning": warning_summary,
            "protection": protection_summary
        },
        f,
        indent=4
    )

# 11. Display results

print("\nFINAL EARLY WARNING RESULTS")

for key, value in warning_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nFINAL PAYLOAD PROTECTION RESULTS")

for key, value in protection_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nFINAL ACTION DISTRIBUTION")
print(df["action"].value_counts().to_string())

print("\nFINAL VERIFICATION")
print("Held-out test scenarios:", len(test_ids))
print("Train-test overlap: 0")
print("Validation-test overlap: 0")
print("Warning policy: Frozen combined warning")
print("Predictions matched at sending hour: YES")
print("AI warnings used for automatic blocking: NO")
print("Ground truth used for decisions: NO")
print("Model retraining: NO")
print("Threshold optimization: NO")
print("Scaler refitting: NO")
print("Results saved in:", OUT)

print("\nFINAL PROTECTION EVALUATION COMPLETED")