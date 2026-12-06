import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data/v42/guard_payload_events.csv")
CONFIG = Path("data/v42/temporal/config.json")

PREDICTIONS = Path(
    "experiments/v42/validation_predictions/"
    "validation_predictions.csv"
)

OUT = Path("experiments/v42/predictive_selective_guard")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - PREDICTIVE SELECTIVE GUARD")
print("=" * 60)

# 1. Load configuration

with open(CONFIG) as f:
    config = json.load(f)

validation_ids = set(config["split_ids"]["validation"])
test_ids = set(config["split_ids"]["test"])

assert not validation_ids.intersection(test_ids)

# 2. Load AI predictions

defects = [
    "corrupted_payload",
    "high_latency",
    "request_overload",
    "service_failure",
    "stale_data",
    "resource_exhaustion"
]

current_cols = [
    f"current_predicted_{d}" for d in defects
]

future_cols = [
    f"future_predicted_{d}" for d in defects
]

prediction_columns = [
    "scenario_id",
    "hour",
    "service"
] + current_cols + future_cols

pred = pd.read_csv(
    PREDICTIONS,
    usecols=prediction_columns
)

assert pred["scenario_id"].isin(validation_ids).all()

assert not pred.duplicated(
    ["scenario_id", "hour", "service"]
).any()

pred["ai_current_warning"] = (
    pred[current_cols].max(axis=1)
)

pred["ai_future_warning"] = (
    pred[future_cols].max(axis=1)
)

pred = pred[
    [
        "scenario_id",
        "hour",
        "service",
        "ai_current_warning",
        "ai_future_warning"
    ]
]

pred = pred.rename(
    columns={
        "hour": "sent_hour",
        "service": "source"
    }
)

# 3. Observable payload columns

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
    "payload_age_at_arrival"
]

results = []
processed = 0

# 4. Process validation payloads

for chunk in pd.read_csv(
    DATA,
    usecols=columns,
    chunksize=100000
):

    df = chunk[
        chunk["scenario_id"].isin(validation_ids)
    ].copy()

    if df.empty:
        continue

    # Match AI predictions at transmission time

    df = df.merge(
        pred,
        on=[
            "scenario_id",
            "sent_hour",
            "source"
        ],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    df["ai_available"] = (
        df["_merge"] == "both"
    )

    df = df.drop(columns="_merge")

    warning_cols = [
        "ai_current_warning",
        "ai_future_warning"
    ]

    df[warning_cols] = (
        df[warning_cols].fillna(0).astype(int)
    )

    # 5. Existing safety checks

    corrupted = df["payload_valid"] != 1
    failed = df["status_code"] >= 500
    slow = df["response_time_ms"] > 200
    stale = df["payload_age_at_arrival"] > 3

    hard_block = corrupted | failed | stale

    rule_quarantine = slow & ~hard_block

    df["baseline_action"] = np.select(
        [hard_block, rule_quarantine],
        ["BLOCK", "QUARANTINE"],
        default="ALLOW"
    )

    # 6. Predictive selective protection

    ai_risk = (
        df["ai_available"]
        & (
            (df["ai_current_warning"] == 1)
            | (df["ai_future_warning"] == 1)
        )
    )

    # Quarantine nonessential payloads with AI warnings.
    # Essential payloads still undergo all safety checks.

    predictive_quarantine = (
        ai_risk
        & (df["essential"] == 0)
        & ~hard_block
    )

    final_quarantine = (
        rule_quarantine | predictive_quarantine
    )

    df["action"] = np.select(
        [hard_block, final_quarantine],
        ["BLOCK", "QUARANTINE"],
        default="ALLOW"
    )

    # 7. Decision explanations

    df["reason"] = ""

    checks = [
        (corrupted, "CORRUPTED_PAYLOAD"),
        (failed, "SERVICE_FAILURE"),
        (slow, "HIGH_LATENCY"),
        (stale, "STALE_DATA"),
        (
            predictive_quarantine,
            "AI_PREDICTIVE_WARNING"
        )
    ]

    for condition, reason in checks:
        df.loc[condition, "reason"] += reason + "|"

    df["reason"] = df["reason"].str.rstrip("|")

    df.loc[
        df["action"] == "ALLOW",
        "reason"
    ] = "PASSED_CHECKS"

    results.append(df)

    processed += len(df)

    print("Processed validation payloads:", processed)

# 8. Combine results

if not results:
    raise RuntimeError("No validation payloads found")

result = pd.concat(results, ignore_index=True)

assert result["scenario_id"].isin(validation_ids).all()

assert not result["scenario_id"].isin(test_ids).any()

assert not result.duplicated(
    ["scenario_id", "payload_id"]
).any()

# Verify original hard blocks are preserved

assert (
    result.loc[
        result["baseline_action"] == "BLOCK",
        "action"
    ] == "BLOCK"
).all()

# 9. Compare protection decisions

actions = ["ALLOW", "QUARANTINE", "BLOCK"]

summary = pd.DataFrame({
    "action": actions,

    "baseline_count": (
        result["baseline_action"]
        .value_counts()
        .reindex(actions, fill_value=0)
        .values
    ),

    "predictive_count": (
        result["action"]
        .value_counts()
        .reindex(actions, fill_value=0)
        .values
    )
})

summary["difference"] = (
    summary["predictive_count"]
    - summary["baseline_count"]
)

additional_quarantine = (
    (result["baseline_action"] == "ALLOW")
    & (result["action"] == "QUARANTINE")
).sum()

coverage = result["ai_available"].mean() * 100

# 10. Save outputs

result.to_csv(
    OUT / "validation_predictive_decisions.csv",
    index=False
)

summary.to_csv(
    OUT / "guard_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("PREDICTIVE SELECTIVE GUARD RESULTS")
print("=" * 60)

print(summary.to_string(index=False))

print("\nTotal payloads:", len(result))

print(
    "AI prediction coverage:",
    round(coverage, 2),
    "%"
)

print(
    "Additional AI quarantines:",
    additional_quarantine
)

print("Original hard blocks preserved: YES")
print("Ground-truth labels used for decisions: NO")
print("Test payloads evaluated: NO")
print("Model retraining: NO")
print("Results saved in:", OUT)

print("\nPREDICTIVE SELECTIVE GUARD COMPLETED")