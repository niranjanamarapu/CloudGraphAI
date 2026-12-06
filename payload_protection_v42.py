import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data/v42/guard_payload_events.csv")
CONFIG = Path("data/v42/temporal/config.json")
OUT = Path("experiments/v42/payload_protection")

OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - PAYLOAD PROTECTION")
print("=" * 60)

with open(CONFIG) as f:
    config = json.load(f)

validation_ids = set(config["split_ids"]["validation"])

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

# Process validation payloads only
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

    # Observable payload checks
    corrupted = df["payload_valid"] != 1
    failed = df["status_code"] >= 500
    slow = df["response_time_ms"] > 200
    stale = df["payload_age_at_arrival"] > 3

    # Confirmed unsafe payloads
    hard_block = corrupted | failed | stale

    # Payloads requiring further inspection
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

    results.append(df)

    print(
        "Processed validation payloads:",
        sum(len(r) for r in results)
    )

if not results:
    raise RuntimeError("No validation payloads found")

result = pd.concat(results, ignore_index=True)

assert result["scenario_id"].isin(
    validation_ids
).all()

assert not result.duplicated(
    ["scenario_id", "payload_id"]
).any()

result.to_csv(
    OUT / "validation_payload_decisions.csv",
    index=False
)

summary = (
    result["action"]
    .value_counts()
    .reindex(
        ["ALLOW", "QUARANTINE", "BLOCK"],
        fill_value=0
    )
    .rename_axis("action")
    .reset_index(name="count")
)

summary["percentage"] = (
    summary["count"] / len(result) * 100
)

summary.to_csv(
    OUT / "validation_protection_summary.csv",
    index=False
)

print("\nPAYLOAD PROTECTION RESULTS")
print(summary.to_string(index=False))

print("\nTotal payloads:", len(result))
print("Validation scenarios:",
      result["scenario_id"].nunique())

print("Ground-truth labels used for decisions: NO")
print("Test payloads evaluated: NO")
print("Original datasets unchanged")
print("Original models unchanged")
print("Results saved in:", OUT)

print("\nPAYLOAD PROTECTION COMPLETED")