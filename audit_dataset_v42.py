
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data/v42")
OUTPUT_DIR = Path("experiments/v42/dataset_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFECTS = [
    "corrupted_payload",
    "high_latency",
    "request_overload",
    "service_failure",
    "stale_data",
    "resource_exhaustion"
]

FEATURES = [
    "cpu_usage",
    "requests",
    "latency_ms",
    "error_rate",
    "available",
    "payload_validity",
    "payload_age_hours",
    "cost_usd"
]

SERVICES = {
    "Database",
    "Cache",
    "Storage",
    "Application_Server",
    "API_Gateway"
}

print("=" * 60)
print("CLOUDGRAPH AI V4.2 - DATASET QUALITY AUDIT")
print("=" * 60)

df = pd.read_csv(
    DATA_DIR / "guard_service_metrics.csv"
)

df = df.sort_values(
    ["scenario_id", "service", "hour"]
).reset_index(drop=True)

# =====================================================
# 1. DATA INTEGRITY
# =====================================================

print("\nDATA INTEGRITY")

duplicates = df.duplicated(
    ["scenario_id", "hour", "service"]
).sum()

missing = df[FEATURES].isna().sum().sum()

nonfinite = (
    ~np.isfinite(df[FEATURES].to_numpy())
).sum()

print("Total observations:", len(df))
print("Scenarios:", df["scenario_id"].nunique())
print("Duplicate observations:", duplicates)
print("Missing feature values:", missing)
print("Nonfinite feature values:", nonfinite)

assert duplicates == 0
assert missing == 0
assert nonfinite == 0
assert set(df["service"]) == SERVICES

# =====================================================
# 2. GRAPH COMPLETENESS
# =====================================================

graph_sizes = df.groupby(
    ["scenario_id", "hour"]
).size()

incomplete = int((graph_sizes != 5).sum())

print("\nGRAPH VALIDATION")
print("Total graph snapshots:", len(graph_sizes))
print("Incomplete graphs:", incomplete)

assert incomplete == 0

# =====================================================
# 3. DEFECT DISTRIBUTION
# =====================================================

print("\nDEFECT DISTRIBUTION")

labels = ["label_" + d for d in DEFECTS]

for label in labels:

    assert df[label].isin([0, 1]).all()

    positives = int(df[label].sum())

    prevalence = 100 * df[label].mean()

    print(
        label,
        "| Positives:", positives,
        "| Prevalence:", round(prevalence, 4), "%"
    )

print(
    "Multiple defect observations:",
    int((df[labels].sum(axis=1) > 1).sum())
)

assert (
    df[labels].sum(axis=1) == df["defect_count"]
).all()

# =====================================================
# 4. FEATURE-LABEL CORRELATIONS
# =====================================================

print("\nFEATURE-LABEL CORRELATIONS")

correlation_rows = []

for label in labels:

    correlations = df[FEATURES].corrwith(
        df[label]
    ).dropna()

    strongest = correlations.abs().sort_values(
        ascending=False
    ).head(3)

    print("\n", label)

    for feature in strongest.index:

        value = correlations[feature]

        print(feature, ":", round(value, 6))

        correlation_rows.append({
            "label": label,
            "feature": feature,
            "correlation": value
        })

pd.DataFrame(correlation_rows).to_csv(
    OUTPUT_DIR / "feature_correlations.csv",
    index=False
)

# =====================================================
# 5. FEATURE DISTRIBUTION OVERLAP
# =====================================================

print("\nHEALTHY VS DEFECTIVE FEATURE OVERLAP")

feature_mapping = {
    "corrupted_payload": "payload_validity",
    "high_latency": "latency_ms",
    "request_overload": "requests",
    "service_failure": "error_rate",
    "stale_data": "payload_age_hours",
    "resource_exhaustion": "cpu_usage"
}

overlap_rows = []

for defect, feature in feature_mapping.items():

    label = "label_" + defect

    healthy = df.loc[df[label] == 0, feature]
    defective = df.loc[df[label] == 1, feature]

    bins = np.linspace(
        df[feature].min(),
        df[feature].max(),
        101
    )

    h1, _ = np.histogram(healthy, bins=bins)
    h2, _ = np.histogram(defective, bins=bins)

    h1 = h1 / max(h1.sum(), 1)
    h2 = h2 / max(h2.sum(), 1)

    overlap = float(np.minimum(h1, h2).sum())

    print(
        defect,
        "| Overlap:",
        round(overlap * 100, 2), "%"
    )

    overlap_rows.append({
        "defect": defect,
        "feature": feature,
        "healthy_mean": healthy.mean(),
        "defective_mean": defective.mean(),
        "overlap_percent": overlap * 100
    })

pd.DataFrame(overlap_rows).to_csv(
    OUTPUT_DIR / "distribution_overlap.csv",
    index=False
)

# =====================================================
# 6. FUTURE TARGET VERIFICATION
# =====================================================

print("\nFUTURE CASCADE TARGET VALIDATION")

grouped = df.groupby(
    ["scenario_id", "service"],
    sort=False
)

valid = df["future_target_valid"] == 1

expected_valid = (
    grouped["hour"].shift(-4).notna()
)

assert (valid == expected_valid).all()

target_errors = 0
timing_errors = 0

future_columns = []

for defect in DEFECTS:

    cascade = "cascade_" + defect
    target = "future_cascade_" + defect
    timing = "timing_" + defect
    label = "label_" + defect

    future_columns.append(target)

    expected = np.zeros(len(df), dtype=int)
    expected_timing = np.full(len(df), -1)

    eligible = (
        valid & (df[label] == 0)
    ).to_numpy()

    for step in range(1, 5):

        future = (
            grouped[cascade].shift(-step)
            .fillna(0).to_numpy() == 1
        )

        hit = eligible & future & (expected == 0)

        expected_timing[hit] = step
        expected[hit] = 1

    expected[~valid.to_numpy()] = -1

    target_errors += int(
        (df[target].to_numpy() != expected).sum()
    )

    timing_errors += int(
        (
            df[timing].to_numpy()
            != expected_timing
        ).sum()
    )

assert (
    df[future_columns].max(axis=1)
    == df["future_cascade_risk"]
).all()

print("Valid future observations:", int(valid.sum()))
print("Incomplete future observations:", int((~valid).sum()))
print("Future target errors:", target_errors)
print("Timing label errors:", timing_errors)

assert target_errors == 0
assert timing_errors == 0

positive = int(
    (df.loc[valid, "future_cascade_risk"] == 1).sum()
)

print("Future positive observations:", positive)

print(
    "Future positive prevalence:",
    round(100 * positive / valid.sum(), 4), "%"
)

# =====================================================
# 7. PAYLOAD VALIDATION
# =====================================================

print("\nPAYLOAD VALIDATION")

payload_count = 0
unsafe_count = 0
post_recovery_count = 0
stale_errors = 0
arrival_errors = 0
unsafe_label_errors = 0

for chunk in pd.read_csv(
    DATA_DIR / "guard_payload_events.csv",
    chunksize=100000,
    keep_default_na=False
):

    payload_count += len(chunk)

    unsafe_count += int(
        chunk["unsafe_payload"].sum()
    )

    post_recovery_count += int(
        (
            chunk["unsafe_payload"]
            * chunk["post_recovery_arrival"]
        ).sum()
    )

    actual_stale = chunk[
        "payload_defects"
    ].str.contains("STALE_DATA", regex=False)

    expected_stale = (
        chunk["payload_age_at_arrival"] > 3
    )

    stale_errors += int(
        (actual_stale != expected_stale).sum()
    )

    arrival_errors += int(
        (
            chunk["arrival_hour"]
            != chunk["sent_hour"]
            + chunk["transmission_delay_hours"]
        ).sum()
    )

    unsafe_label_errors += int(
        (
            (chunk["payload_defects"] != "")
            != (chunk["unsafe_payload"] == 1)
        ).sum()
    )

print("Total payloads:", payload_count)
print("Unsafe payloads:", unsafe_count)
print("Post-recovery unsafe payloads:", post_recovery_count)
print("Stale-data label mismatches:", stale_errors)
print("Arrival timing errors:", arrival_errors)
print("Unsafe label errors:", unsafe_label_errors)

assert stale_errors == 0
assert arrival_errors == 0
assert unsafe_label_errors == 0

# =====================================================
# 8. INPUT FEATURE SAFETY
# =====================================================

for feature in FEATURES:

    assert not feature.startswith(
        ("label_", "future_", "timing_", "cascade_")
    )

    assert feature not in [
        "anomaly",
        "root_cause",
        "defect_count",
        "scenario_id"
    ]

print("\nInput feature allowlist: PASSED")

print("\n" + "=" * 60)
print("V4.2 DATASET QUALITY AUDIT COMPLETED")
print("Structural validation: PASSED")
print("Future target validation: PASSED")
print("Payload consistency validation: PASSED")
print("Original datasets unchanged")
print("Results saved in:", OUTPUT_DIR)
print("=" * 60)

