
from pathlib import Path
import json
import shutil

import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")

OUT = Path("data/v42/temporal_enhanced")

OUT.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

ROLLING_WINDOW = 3

config = json.loads(
    (DATA / "config.json").read_text()
)

original_features = config["features"]

edges = np.load(DATA / "edge_index.npy")

assert len(original_features) == 8

print("=" * 65)
print("CLOUDGRAPH AI V4.2 - ENHANCED TEMPORAL FEATURES")
print("=" * 65)


# =====================================================
# 2. FEATURE NAMES
# =====================================================

feature_names = list(original_features)

for suffix in [
    "lag1",
    "change",
    "rolling_mean",
    "rolling_std",
    "upstream_mean"
]:

    feature_names.extend([
        f"{feature}_{suffix}"
        for feature in original_features
    ])

feature_names.extend([
    f"service_identity_{i}"
    for i in range(5)
])

assert len(feature_names) == 53

assert len(set(feature_names)) == 53


# =====================================================
# 3. FEATURE ENGINEERING
# =====================================================

def engineer_features(x):

    x = x.astype(np.float32)

    scenarios, hours, nodes, features = x.shape

    assert nodes == 5
    assert features == 8

    # -------------------------------------------------
    # Previous-hour observations
    # -------------------------------------------------

    lag1 = np.empty_like(x)

    lag1[:, 0] = x[:, 0]

    lag1[:, 1:] = x[:, :-1]

    # -------------------------------------------------
    # Hour-to-hour change
    # -------------------------------------------------

    change = x - lag1

    # -------------------------------------------------
    # Historical rolling statistics
    # -------------------------------------------------

    rolling_mean = np.empty_like(x)

    rolling_std = np.empty_like(x)

    for hour in range(hours):

        start = max(
            0,
            hour - ROLLING_WINDOW + 1
        )

        history = x[:, start:hour + 1]

        rolling_mean[:, hour] = history.mean(
            axis=1
        )

        rolling_std[:, hour] = history.std(
            axis=1
        )

    # -------------------------------------------------
    # Upstream dependency aggregation
    # -------------------------------------------------

    upstream = np.zeros_like(x)

    for destination in range(nodes):

        sources = edges[
            0,
            edges[1] == destination
        ]

        sources = sources[
            sources != destination
        ]

        sources = np.unique(sources)

        if len(sources) > 0:

            upstream[:, :, destination, :] = (
                x[:, :, sources, :].mean(axis=2)
            )

    # -------------------------------------------------
    # Service identity encoding
    # -------------------------------------------------

    identity = np.eye(
        nodes,
        dtype=np.float32
    )

    identity = np.broadcast_to(
        identity[None, None, :, :],
        (scenarios, hours, nodes, nodes)
    )

    # -------------------------------------------------
    # Combine all features
    # -------------------------------------------------

    enhanced = np.concatenate(
        [
            x,
            lag1,
            change,
            rolling_mean,
            rolling_std,
            upstream,
            identity
        ],
        axis=-1
    )

    assert enhanced.shape[-1] == 53

    assert np.isfinite(enhanced).all()

    return enhanced


# =====================================================
# 4. TEMPORAL LEAKAGE CHECK
# =====================================================

def verify_temporal_safety(x):

    sample = x[:2].copy()

    original = engineer_features(sample)

    modified = sample.copy()

    cutoff = 10

    # Modify future observations only.

    modified[:, cutoff + 1:] += 100

    changed = engineer_features(modified)

    # Historical features must remain identical.

    np.testing.assert_allclose(
        original[:, :cutoff + 1],
        changed[:, :cutoff + 1],
        rtol=0,
        atol=0
    )

    print("Temporal leakage perturbation test: PASSED")


# =====================================================
# 5. TRAINING-ONLY SCALER
# =====================================================

scaler = StandardScaler()

print("\nPreparing training feature scaler...")

with np.load(DATA / "train.npz") as d:

    x_train = d["x"]

    verify_temporal_safety(x_train)

    # Fit incrementally to reduce memory usage.

    for start in range(0, len(x_train), 50):

        batch = x_train[start:start + 50]

        enhanced = engineer_features(batch)

        # Scale numerical features only.
        # Preserve the five one-hot identity features.

        numerical = enhanced[..., :48]

        scaler.partial_fit(
            numerical.reshape(-1, 48)
        )

    del x_train

joblib.dump(
    scaler,
    OUT / "scaler.pkl"
)

print("Scaler fitted on training scenarios only")


# =====================================================
# 6. PROCESS ALL DATASET SPLITS
# =====================================================

for split in SPLITS:

    print("\nProcessing:", split.upper())

    with np.load(DATA / f"{split}.npz") as d:

        # Preserve every original target and metadata
        # array without modifying its values.

        arrays = {
            key: d[key]
            for key in d.files
            if key != "x"
        }

        x = d["x"]

    enhanced_x = np.empty(
        (*x.shape[:-1], 53),
        dtype=np.float32
    )

    for start in range(0, len(x), 50):

        end = min(start + 50, len(x))

        batch = engineer_features(
            x[start:end]
        )

        numerical = batch[..., :48]

        scaled = scaler.transform(
            numerical.reshape(-1, 48)
        )

        batch[..., :48] = scaled.reshape(
            numerical.shape
        )

        enhanced_x[start:end] = batch

    assert np.isfinite(enhanced_x).all()

    arrays["x"] = enhanced_x

    np.savez_compressed(
        OUT / f"{split}.npz",
        **arrays
    )

    print("Scenarios:", len(x))

    print("Original shape:", x.shape)

    print("Enhanced shape:", enhanced_x.shape)

    print("Missing/nonfinite values: 0")

    print("Original targets preserved")

    del x, enhanced_x, arrays, batch
    del numerical, scaled


# =====================================================
# 7. SAVE GRAPH AND CONFIGURATION
# =====================================================

shutil.copy2(
    DATA / "edge_index.npy",
    OUT / "edge_index.npy"
)

config["original_features"] = original_features

config["features"] = feature_names

config["num_features"] = len(feature_names)

config["rolling_window"] = ROLLING_WINDOW

config["feature_engineering"] = True

config["numerical_features"] = 48

config["identity_features"] = 5

config["source_directory"] = str(DATA)

(OUT / "config.json").write_text(
    json.dumps(config, indent=4)
)


# =====================================================
# 8. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("ENHANCED FEATURE ENGINEERING COMPLETED")
print("=" * 65)

print("Original features: 8")
print("Enhanced features: 53")
print("Additional features: 45")
print("Historical rolling window: 3 hours")
print("Scenario splits preserved")
print("Graph structure preserved")
print("Target labels preserved")
print("Future observations excluded from features")
print("Original datasets unchanged")
print("Original trained models unchanged")
print("Files saved in:", OUT)

print("=" * 65)

