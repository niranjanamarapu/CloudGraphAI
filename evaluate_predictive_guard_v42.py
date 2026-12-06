import json
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("data/v42/guard_payload_events.csv")

CONFIG = Path("data/v42/temporal/config.json")

DECISIONS = Path(
    "experiments/v42/predictive_selective_guard/"
    "validation_predictive_decisions.csv"
)

OUT = Path("experiments/v42/guard_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - GUARD EFFECTIVENESS")
print("=" * 60)

# 1. Load validation scenario IDs

with open(CONFIG) as f:
    config = json.load(f)

validation_ids = set(
    config["split_ids"]["validation"]
)

test_ids = set(
    config["split_ids"]["test"]
)

assert not validation_ids.intersection(test_ids)

# 2. Load saved protection decisions

decisions = pd.read_csv(DECISIONS)

assert decisions["scenario_id"].isin(
    validation_ids
).all()

assert not decisions.duplicated(
    ["scenario_id", "payload_id"]
).any()

# 3. Load ground truth for evaluation only

columns = [
    "scenario_id",
    "payload_id",
    "unsafe_payload",
    "post_recovery_arrival"
]

parts = []

for chunk in pd.read_csv(
    DATA,
    usecols=columns,
    chunksize=100000
):

    selected = chunk[
        chunk["scenario_id"].isin(validation_ids)
    ]

    if not selected.empty:
        parts.append(selected.copy())

truth = pd.concat(parts, ignore_index=True)

# 4. Match decisions with ground truth

df = decisions.merge(
    truth,
    on=["scenario_id", "payload_id"],
    how="left",
    validate="one_to_one"
)

assert len(df) == len(decisions)
assert len(df) == len(truth)

assert df[
    ["unsafe_payload", "post_recovery_arrival"]
].notna().all().all()

assert df["unsafe_payload"].isin([0, 1]).all()

assert not df["scenario_id"].isin(test_ids).any()

unsafe = df["unsafe_payload"] == 1
safe = ~unsafe

post_recovery_unsafe = (
    unsafe
    & (df["post_recovery_arrival"] == 1)
)

def percentage(numerator, denominator):

    if denominator == 0:
        return np.nan

    return 100 * numerator / denominator


# 5. Evaluate protection policies

def evaluate(column, name):

    intercepted = df[column].isin(
        ["BLOCK", "QUARANTINE"]
    )

    blocked = df[column] == "BLOCK"
    quarantined = df[column] == "QUARANTINE"
    allowed = df[column] == "ALLOW"

    tp = int((unsafe & intercepted).sum())
    fp = int((safe & intercepted).sum())
    fn = int((unsafe & allowed).sum())
    tn = int((safe & allowed).sum())

    return {
        "policy": name,

        "total_payloads": len(df),

        "unsafe_payloads": int(unsafe.sum()),

        "unsafe_intercepted": tp,

        "unsafe_allowed": fn,

        "safe_intercepted": fp,

        "safe_allowed": tn,

        "unsafe_interception_pct": percentage(
            tp, unsafe.sum()
        ),

        "intervention_precision_pct": percentage(
            tp, tp + fp
        ),

        "safe_intervention_pct": percentage(
            fp, safe.sum()
        ),

        "safe_quarantine_pct": percentage(
            (safe & quarantined).sum(),
            safe.sum()
        ),

        "safe_block_pct": percentage(
            (safe & blocked).sum(),
            safe.sum()
        ),

        "post_recovery_unsafe_total": int(
            post_recovery_unsafe.sum()
        ),

        "post_recovery_unsafe_intercepted": int(
            (post_recovery_unsafe & intercepted).sum()
        ),

        "post_recovery_interception_pct": percentage(
            (post_recovery_unsafe & intercepted).sum(),
            post_recovery_unsafe.sum()
        )
    }


baseline = evaluate(
    "baseline_action",
    "Rule-based"
)

predictive = evaluate(
    "action",
    "Predictive selective guard"
)

summary = pd.DataFrame([
    baseline,
    predictive
])

# 6. Evaluate additional AI interventions

additional = (
    (df["baseline_action"] == "ALLOW")
    & (df["action"] == "QUARANTINE")
)

additional_total = int(additional.sum())

additional_unsafe = int(
    (additional & unsafe).sum()
)

additional_safe = int(
    (additional & safe).sum()
)

additional_post_recovery = int(
    (additional & post_recovery_unsafe).sum()
)

ai_summary = {
    "additional_quarantines": additional_total,

    "additional_unsafe_intercepted":
        additional_unsafe,

    "additional_safe_quarantined":
        additional_safe,

    "additional_post_recovery_unsafe":
        additional_post_recovery,

    "additional_intervention_precision_pct":
        percentage(
            additional_unsafe,
            additional_total
        ),

    "additional_safe_quarantine_pct":
        percentage(
            additional_safe,
            safe.sum()
        ),

    "interception_improvement_percentage_points":
        predictive["unsafe_interception_pct"]
        - baseline["unsafe_interception_pct"]
}

# 7. Save results

summary.to_csv(
    OUT / "protection_effectiveness.csv",
    index=False
)

pd.DataFrame([ai_summary]).to_csv(
    OUT / "additional_ai_effectiveness.csv",
    index=False
)

# 8. Display results

print("\nPROTECTION EFFECTIVENESS")

print(
    summary.set_index("policy")
    .T.to_string()
)

print("\nADDITIONAL AI INTERVENTIONS")

for key, value in ai_summary.items():

    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\n" + "=" * 60)

if additional_unsafe == 0:

    print(
        "AI did not intercept additional "
        "ground-truth unsafe payloads."
    )

    print(
        "Additional quarantines represent "
        "preventive intervention overhead."
    )

else:

    print(
        "AI intercepted additional "
        "ground-truth unsafe payloads."
    )

print("=" * 60)

print("Validation scenarios:", df["scenario_id"].nunique())
print("Total evaluated payloads:", len(df))
print("Ground truth used for evaluation only: YES")
print("Protection decisions modified: NO")
print("Test payloads evaluated: NO")
print("Model retraining: NO")
print("Results saved in:", OUT)

print("\nGUARD EFFECTIVENESS EVALUATION COMPLETED")