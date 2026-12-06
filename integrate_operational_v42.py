import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("experiments/v42")

TEST = ROOT / "test_evaluation"
PROTECTION = ROOT / "final_protection"
TIMING = ROOT / "timing_test_evaluation"

OUT = ROOT / "operational_integration"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - OPERATIONAL INTEGRATION")
print("=" * 60)

# 1. Load existing evaluated results

services = pd.read_csv(
    TEST / "test_predictions.csv"
)

payloads = pd.read_csv(
    PROTECTION / "final_test_payload_decisions.csv"
)

model_summary = pd.read_csv(
    TEST / "test_summary.csv"
)

current_metrics = pd.read_csv(
    TEST / "current_test_metrics.csv"
)

future_metrics = pd.read_csv(
    TEST / "future_test_metrics.csv"
)

warning_metrics = pd.read_csv(
    PROTECTION / "final_warning_metrics.csv"
)

protection_metrics = pd.read_csv(
    PROTECTION / "final_protection_metrics.csv"
)

timing_metrics = pd.read_csv(
    TIMING / "timing_test_comparison.csv"
)

timing_predictions = pd.read_csv(
    TIMING / "timing_test_predictions.csv"
)

print("\nAll evaluation files loaded")

# 2. Validate identifiers

service_keys = [
    "scenario_id",
    "hour",
    "service"
]

payload_keys = [
    "scenario_id",
    "payload_id"
]

assert not services.duplicated(
    service_keys
).any()

assert not payloads.duplicated(
    payload_keys
).any()

assert set(services["scenario_id"]) == set(
    payloads["scenario_id"]
)

assert services["scenario_id"].nunique() == 300

# 3. Define supported defects

DEFECTS = [
    "corrupted_payload",
    "high_latency",
    "request_overload",
    "service_failure",
    "stale_data",
    "resource_exhaustion"
]

current_cols = [
    f"current_predicted_{d}"
    for d in DEFECTS
]

future_cols = [
    f"future_predicted_{d}"
    for d in DEFECTS
]

# 4. Generate service-level operational status

services["current_warning"] = (
    services[current_cols].max(axis=1)
)

services["future_warning"] = (
    services[future_cols].max(axis=1)
)

services["current_defect_count"] = (
    services[current_cols].sum(axis=1)
)

services["future_defect_count"] = (
    services[future_cols].sum(axis=1)
)

services["operational_status"] = np.select(
    [
        services["current_warning"] == 1,
        services["future_warning"] == 1
    ],
    [
        "CURRENT_DEFECT_WARNING",
        "FUTURE_CASCADE_WARNING"
    ],
    default="NO_WARNING"
)

# 5. Identify predicted defect types

def defect_names(frame, prefix):

    output = []

    for row in frame[
        [f"{prefix}_predicted_{d}" for d in DEFECTS]
    ].to_numpy():

        names = [
            defect.upper()
            for defect, flag in zip(DEFECTS, row)
            if flag == 1
        ]

        output.append(
            "|".join(names) if names else "NONE"
        )

    return output


services["predicted_current_defects"] = (
    defect_names(services, "current")
)

services["predicted_future_defects"] = (
    defect_names(services, "future")
)

# 6. Prepare operational service table
# Ground-truth columns excluded

operational_columns = [
    c for c in services.columns
    if "_actual_" not in c
]

operational_services = services[
    operational_columns
].copy()

# 7. Integrate payload protection decisions

assert payloads["action"].isin(
    ["ALLOW", "BLOCK", "QUARANTINE"]
).all()

payload_summary = (
    payloads.groupby(
        ["scenario_id", "sent_hour", "source"]
    )
    .agg(
        total_payloads=("payload_id", "size"),
        allowed_payloads=(
            "action",
            lambda x: (x == "ALLOW").sum()
        ),
        blocked_payloads=(
            "action",
            lambda x: (x == "BLOCK").sum()
        ),
        quarantined_payloads=(
            "action",
            lambda x: (x == "QUARANTINE").sum()
        ),
        early_warnings=("early_warning", "sum")
    )
    .reset_index()
    .rename(columns={
        "sent_hour": "hour",
        "source": "service"
    })
)

integrated = operational_services.merge(
    payload_summary,
    on=service_keys,
    how="outer",
    validate="one_to_one",
    indicator=True
)

integrated["ai_prediction_available"] = (
    integrated["_merge"] != "right_only"
)

integrated["operational_status"] = (
    integrated["operational_status"]
    .fillna("AI_PREDICTION_UNAVAILABLE")
)

count_columns = [
    "total_payloads",
    "allowed_payloads",
    "blocked_payloads",
    "quarantined_payloads",
    "early_warnings"
]

integrated[count_columns] = (
    integrated[count_columns]
    .fillna(0)
    .astype(int)
)

integrated = integrated.drop(
    columns="_merge"
)

assert integrated["total_payloads"].sum() == len(
    payloads
)

# 8. Prepare scenario-level summary

scenario_summary = (
    payloads.groupby("scenario_id")
    .agg(
        total_payloads=("payload_id", "size"),
        allowed=(
            "action",
            lambda x: (x == "ALLOW").sum()
        ),
        blocked=(
            "action",
            lambda x: (x == "BLOCK").sum()
        ),
        quarantined=(
            "action",
            lambda x: (x == "QUARANTINE").sum()
        ),
        early_warnings=("early_warning", "sum")
    )
    .reset_index()
)

# 9. Save dashboard-ready outputs

integrated.to_csv(
    OUT / "integrated_service_status.csv",
    index=False
)

payloads.drop(
    columns=["unsafe_payload", "post_recovery_arrival"],
    errors="ignore"
).to_csv(
    OUT / "integrated_payload_decisions.csv",
    index=False
)

scenario_summary.to_csv(
    OUT / "scenario_summary.csv",
    index=False
)

model_summary.to_csv(
    OUT / "model_performance.csv",
    index=False
)

current_metrics.to_csv(
    OUT / "current_defect_metrics.csv",
    index=False
)

future_metrics.to_csv(
    OUT / "future_cascade_metrics.csv",
    index=False
)

warning_metrics.to_csv(
    OUT / "warning_performance.csv",
    index=False
)

protection_metrics.to_csv(
    OUT / "protection_performance.csv",
    index=False
)

timing_metrics.to_csv(
    OUT / "timing_performance.csv",
    index=False
)

timing_predictions.to_csv(
    OUT / "timing_evaluation_predictions.csv",
    index=False
)

# 10. Final integration summary

summary = {
    "version": "4.2",
    "environment": "Synthetic held-out test replay",
    "test_scenarios": int(
        services["scenario_id"].nunique()
    ),
    "service_observations": int(len(services)),
    "integrated_service_rows": int(len(integrated)),
    "total_payloads": int(len(payloads)),
    "allowed_payloads": int(
        (payloads["action"] == "ALLOW").sum()
    ),
    "blocked_payloads": int(
        (payloads["action"] == "BLOCK").sum()
    ),
    "quarantined_payloads": int(
        (payloads["action"] == "QUARANTINE").sum()
    ),
    "early_warnings": int(
        payloads["early_warning"].sum()
    ),
    "timing_mode": "Evaluation only",
    "model_retraining": False,
    "threshold_optimization": False,
    "original_decisions_modified": False
}

with open(
    OUT / "integration_summary.json",
    "w"
) as f:
    json.dump(summary, f, indent=4)

print("\nFINAL INTEGRATION SUMMARY")
print(json.dumps(summary, indent=4))

print("\nSERVICE STATUS DISTRIBUTION")

print(
    integrated["operational_status"]
    .value_counts()
    .to_string()
)

print("\nFINAL VERIFICATION")
print("Scenario compatibility: PASSED")
print("Duplicate identifier check: PASSED")
print("Payload accounting: PASSED")
print("Original models unchanged")
print("Original datasets unchanged")
print("Timing results preserved separately")
print("Model retraining: NO")
print("Results saved in:", OUT)

print("\nOPERATIONAL INTEGRATION COMPLETED")