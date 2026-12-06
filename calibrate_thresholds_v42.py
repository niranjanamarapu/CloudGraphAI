
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

import train_gat_baseline_v42 as baseline
import train_temporal_gat_gru_v42 as temporal


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path("experiments/v42")

OUT = ROOT / "threshold_calibration"

OUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODELS = [
    {
        "name": "gat_baseline",
        "data": Path("data/v42/temporal"),
        "temporal": False
    },
    {
        "name": "temporal_gat_gru",
        "data": Path("data/v42/temporal"),
        "temporal": True
    },
    {
        "name": "enhanced_gat_gru",
        "data": Path("data/v42/temporal_enhanced"),
        "temporal": True
    }
]


# =====================================================
# 2. THRESHOLD OPTIMIZATION
# =====================================================

def find_best_threshold(y, scores):

    if np.sum(y) == 0:
        return 1.0

    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1]
            + recall[:-1]
            + 1e-12
        )
    )

    best_index = np.argmax(f1)

    return float(thresholds[best_index])


# =====================================================
# 3. EVALUATION METRICS
# =====================================================

def calculate_metrics(y, scores, threshold):

    predicted = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predicted,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),

        "precision": precision_score(
            y, predicted, zero_division=0
        ),

        "recall": recall_score(
            y, predicted, zero_division=0
        ),

        "f1": f1_score(
            y, predicted, zero_division=0
        ),

        "average_precision": (
            average_precision_score(y, scores)
            if np.sum(y) > 0 else 0.0
        ),

        "false_positive_rate": (
            fp / max(fp + tn, 1)
        ),

        "false_negative_rate": (
            fn / max(fn + tp, 1)
        ),

        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }


# =====================================================
# 4. LOAD MODEL AND VALIDATION DATA
# =====================================================

def get_predictions(spec):

    name = spec["name"]

    data_dir = spec["data"]

    model_dir = ROOT / name

    checkpoint = torch.load(
        model_dir / "best_model.pth",
        map_location=DEVICE,
        weights_only=False
    )

    features = checkpoint["features"]

    defects = checkpoint["defects"]

    hidden = checkpoint.get("hidden", 64)

    original_threshold = float(
        checkpoint.get("threshold", 0.5)
    )

    baseline.DATA = data_dir
    temporal.DATA = data_dir

    if spec["temporal"]:

        dataset = temporal.TemporalWindows(
            "validation"
        )

        model = temporal.TemporalGATGRU(
            len(features),
            hidden,
            len(defects)
        )

    else:

        dataset = baseline.Windows(
            "validation"
        )

        model = baseline.GATBaseline(
            len(features),
            hidden,
            len(defects)
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)

    model.eval()

    edges = torch.tensor(
        np.load(data_dir / "edge_index.npy"),
        dtype=torch.long,
        device=DEVICE
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_targets = []
    all_scores = []

    print("\nMODEL:", name)
    print("Input features:", len(features))
    print("Validation samples:", len(dataset))
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Original threshold:", original_threshold)

    with torch.inference_mode():

        for batch_index, (x, y) in enumerate(loader):

            x = x.float().to(DEVICE)

            logits = model(x, edges)

            scores = torch.sigmoid(logits)

            all_scores.append(
                scores.cpu().numpy()
            )

            all_targets.append(
                y.cpu().numpy()
            )

            if (batch_index + 1) % 50 == 0:

                print(
                    f"Processed batch "
                    f"{batch_index + 1}/{len(loader)}"
                )

    y = np.concatenate(
        all_targets
    ).reshape(-1, len(defects))

    scores = np.concatenate(
        all_scores
    ).reshape(-1, len(defects))

    assert y.shape == scores.shape
    assert np.isfinite(scores).all()
    assert np.isin(y, [0, 1]).all()

    return y, scores, defects, original_threshold


# =====================================================
# 5. CALIBRATE EACH MODEL
# =====================================================

def main():

    print("=" * 65)
    print("CLOUDGRAPH AI V4.2 - THRESHOLD CALIBRATION")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Evaluation split: VALIDATION ONLY")

    summary = []

    for spec in MODELS:

        name = spec["name"]

        y, scores, defects, original_threshold = (
            get_predictions(spec)
        )

        model_out = OUT / name

        model_out.mkdir(
            parents=True,
            exist_ok=True
        )

        rows = []

        original_predictions = (
            scores >= original_threshold
        ).astype(int)

        calibrated_predictions = np.zeros_like(
            original_predictions
        )

        for i, defect in enumerate(defects):

            target = y[:, i]

            probability = scores[:, i]

            best_threshold = find_best_threshold(
                target,
                probability
            )

            before = calculate_metrics(
                target,
                probability,
                original_threshold
            )

            after = calculate_metrics(
                target,
                probability,
                best_threshold
            )

            calibrated_predictions[:, i] = (
                probability >= best_threshold
            ).astype(int)

            rows.append({
                "defect": defect,

                "original_threshold":
                    original_threshold,

                "calibrated_threshold":
                    best_threshold,

                "original_f1":
                    before["f1"],

                "calibrated_f1":
                    after["f1"],

                "f1_improvement":
                    after["f1"] - before["f1"],

                "original_precision":
                    before["precision"],

                "calibrated_precision":
                    after["precision"],

                "original_recall":
                    before["recall"],

                "calibrated_recall":
                    after["recall"],

                "average_precision":
                    after["average_precision"],

                "false_positive_rate":
                    after["false_positive_rate"],

                "false_negative_rate":
                    after["false_negative_rate"],

                "false_positives":
                    after["false_positives"],

                "false_negatives":
                    after["false_negatives"],

                "true_positives":
                    after["true_positives"],

                "true_negatives":
                    after["true_negatives"]
            })

        results = pd.DataFrame(rows)

        results.to_csv(
            model_out / "calibrated_metrics.csv",
            index=False
        )

        results[
            ["defect", "calibrated_threshold"]
        ].to_csv(
            model_out / "thresholds.csv",
            index=False
        )

        np.savez_compressed(
            model_out / "validation_predictions.npz",
            targets=y,
            scores=scores,
            defects=np.asarray(defects, dtype=str)
        )

        original_macro_f1 = f1_score(
            y,
            original_predictions,
            average="macro",
            zero_division=0
        )

        calibrated_macro_f1 = f1_score(
            y,
            calibrated_predictions,
            average="macro",
            zero_division=0
        )

        original_micro_f1 = f1_score(
            y,
            original_predictions,
            average="micro",
            zero_division=0
        )

        calibrated_micro_f1 = f1_score(
            y,
            calibrated_predictions,
            average="micro",
            zero_division=0
        )

        summary.append({
            "model": name,

            "macro_ap":
                results["average_precision"].mean(),

            "micro_ap":
                average_precision_score(
                    y, scores, average="micro"
                ),

            "original_macro_f1":
                original_macro_f1,

            "calibrated_macro_f1":
                calibrated_macro_f1,

            "original_micro_f1":
                original_micro_f1,

            "calibrated_micro_f1":
                calibrated_micro_f1
        })

        print("\nDEFECT-SPECIFIC RESULTS")

        print(
            results[[
                "defect",
                "original_threshold",
                "calibrated_threshold",
                "original_f1",
                "calibrated_f1"
            ]].round(4).to_string(index=False)
        )

        print(
            f"\nOriginal macro F1: "
            f"{original_macro_f1:.2%}"
        )

        print(
            f"Calibrated macro F1: "
            f"{calibrated_macro_f1:.2%}"
        )

        print("Results saved in:", model_out)

        del y, scores
        del original_predictions
        del calibrated_predictions

    final = pd.DataFrame(summary)

    final.to_csv(
        OUT / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL THRESHOLD CALIBRATION RESULTS")
    print("=" * 65)

    print(final.round(4).to_string(index=False))

    print("\nOriginal models unchanged")
    print("No model retraining performed")
    print("Test dataset not accessed")
    print("Results saved in:", OUT)

    print("\nTHRESHOLD CALIBRATION COMPLETED")


if __name__ == "__main__":

    main()

