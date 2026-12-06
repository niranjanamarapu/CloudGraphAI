import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("experiments/v42")

DATA = Path("data/v42/guard_payload_events.csv")

PRED = (
    ROOT / "predictive_selective_guard"
    / "validation_predictive_decisions.csv"
)

OUT = ROOT / "early_warning_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - EARLY WARNING EVALUATION")
print("=" * 60)

# Load existing validation predictions
df = pd.read_csv(PRED)

# Load ground truth for evaluation only
truth = pd.read_csv(
    DATA,
    usecols=[
        "scenario_id",
        "payload_id",
        "unsafe_payload",
        "post_recovery_arrival"
    ]
)

df = df.merge(
    truth,
    on=["scenario_id", "payload_id"],
    how="left",
    validate="one_to_one"
)

assert df["unsafe_payload"].notna().all()

available = (
    df["ai_available"].astype(str).str.lower()
    .isin(["true", "1", "1.0"])
)

# Evaluate future warnings separately
warning = (
    available
    & (df["ai_future_warning"] == 1)
)

unsafe = df["unsafe_payload"] == 1
safe = ~unsafe

post_recovery = (
    unsafe
    & (df["post_recovery_arrival"] == 1)
)

lead_time = df["arrival_hour"] - df["sent_hour"]

assert (lead_time > 0).all()

tp = int((warning & unsafe).sum())
fp = int((warning & safe).sum())
fn = int((~warning & unsafe).sum())
tn = int((~warning & safe).sum())


def pct(a, b):
    return float(100 * a / b) if b else 0.0


summary = {
    "total_payloads": len(df),
    "ai_coverage_pct": pct(
        available.sum(), len(df)
    ),
    "total_future_warnings": int(warning.sum()),
    "unsafe_payloads_warned": tp,
    "safe_payloads_warned": fp,
    "unsafe_payloads_not_warned": fn,
    "safe_payloads_not_warned": tn,
    "warning_precision_pct": pct(tp, tp + fp),
    "unsafe_warning_coverage_pct": pct(tp, tp + fn),
    "covered_unsafe_warning_pct": pct(
        tp, (available & unsafe).sum()
    ),
    "safe_warning_rate_pct": pct(fp, safe.sum()),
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

df["early_warning"] = warning.astype(int)

df["advance_warning_hours"] = np.where(
    warning, lead_time, 0
)

df.to_csv(
    OUT / "early_warning_predictions.csv",
    index=False
)

with open(OUT / "early_warning_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nEARLY WARNING RESULTS")

for key, value in summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

print("\nFINAL VERIFICATION")
print("Ground truth used for evaluation only: YES")
print("Model retraining: NO")
print("Protection decisions modified: NO")
print("Test payloads evaluated: NO")
print("Original datasets unchanged")
print("Results saved in:", OUT)

print("\nEARLY WARNING EVALUATION COMPLETED")