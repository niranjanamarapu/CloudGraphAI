
from pathlib import Path

import json
import numpy as np

import train_gat_baseline_v42 as baseline
import train_temporal_gat_gru_v42 as temporal


# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal_enhanced")

OUT = Path(
    "experiments/v42/enhanced_gat_gru"
)


# =====================================================
# 2. DATASET VALIDATION
# =====================================================

def validate_dataset():

    print("=" * 65)
    print("CLOUDGRAPH AI V4.2 - ENHANCED GATv2 + GRU")
    print("=" * 65)

    config = json.loads(
        (DATA / "config.json").read_text()
    )

    assert len(config["features"]) == 53
    assert len(config["defects"]) == 6

    for split in ["train", "validation"]:

        with np.load(DATA / f"{split}.npz") as d:

            x = d["x"]
            y = d["future_cascade"]

            assert x.shape[-1] == 53
            assert x.shape[-2] == 5
            assert y.shape[-1] == 6

            assert np.isfinite(x).all()

            assert np.isin(y, [0, 1]).all()

            print(
                f"{split.upper()} input shape:",
                x.shape
            )

            print(
                f"{split.upper()} target shape:",
                y.shape
            )

    print("Enhanced dataset validation: PASSED")
    print("Input features: 53")
    print("Historical window: 6 hours")
    print("Prediction horizon: 4 hours")
    print("Defect categories: 6")
    print("=" * 65)


# =====================================================
# 3. ENHANCED MODEL TRAINING
# =====================================================

def main():

    validate_dataset()

    # Redirect both existing modules to
    # the enhanced dataset.

    baseline.DATA = DATA
    temporal.DATA = DATA

    # Preserve previously trained models.

    baseline.OUT = OUT
    temporal.OUT = OUT

    # Verify architecture and gradient flow.

    temporal.smoke_test()

    # Use temporal sequences and GRU architecture.

    baseline.Windows = temporal.TemporalWindows

    baseline.GATBaseline = temporal.TemporalGATGRU

    # Execute existing training pipeline.

    baseline.main()

    print("\n" + "=" * 65)

    print("ENHANCED GATv2 + GRU TRAINING COMPLETED")

    print("Input features: 53")
    print("Historical window: 6 hours")
    print("Prediction horizon: 4 hours")
    print("Original models preserved")
    print("Test performance not evaluated")
    print("Results saved in:", OUT)

    print("=" * 65)


if __name__ == "__main__":

    main()

