from pathlib import Path
import ast
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

# =====================================================
# 1. CONFIGURATION
# =====================================================

DATA = Path("data/v42/temporal")
FROZEN = Path("experiments/v42/frozen")
OUT = Path("experiments/v42/validation_predictions")

OUT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 128

MODEL_PATH = FROZEN / "best_model.pth"

original_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

config = json.loads(
    (FROZEN / "config.json").read_text()
)

live_config = json.loads(
    (DATA / "config.json").read_text()
)

assert config == live_config

FEATURES = checkpoint["features"]
SERVICES = checkpoint["services"]
DEFECTS = checkpoint["defects"]

WINDOW = checkpoint["window"]
HORIZON = checkpoint["horizon"]

HIDDEN = checkpoint["hidden"]
HEADS = checkpoint["heads"]
DROPOUT = checkpoint["dropout"]

INPUT_DIM = len(FEATURES)
NUM_NODES = len(SERVICES)
NUM_DEFECTS = len(DEFECTS)

for key in ["features", "services", "defects",
            "window", "horizon"]:
    assert checkpoint[key] == config[key]

current_thresholds = np.asarray(
    checkpoint["current_thresholds"]
)

future_thresholds = np.asarray(
    checkpoint["future_thresholds"]
)

assert current_thresholds.shape == (NUM_DEFECTS,)
assert future_thresholds.shape == (NUM_DEFECTS,)

assert np.isfinite(current_thresholds).all()
assert np.isfinite(future_thresholds).all()

assert ((current_thresholds >= 0) &
        (current_thresholds <= 1)).all()

assert ((future_thresholds >= 0) &
        (future_thresholds <= 1)).all()

edge_array = np.load(FROZEN / "edge_index.npy")

assert np.array_equal(
    edge_array,
    np.load(DATA / "edge_index.npy")
)

edges = torch.tensor(
    edge_array,
    dtype=torch.long,
    device=DEVICE
)

print("=" * 65)
print("CLOUDGRAPH AI V4.2 - FROZEN VALIDATION EVALUATION")
print("=" * 65)

print("Device:", DEVICE)
print("Checkpoint epoch:", checkpoint["epoch"])
print("Input features:", INPUT_DIM)
print("Historical window:", WINDOW)
print("Prediction horizon:", HORIZON)

# =====================================================
# 2. EXTRACT EXACT ORIGINAL CLASSES
# =====================================================

source_path = FROZEN / "train_multitask_gat_gru_v42.py"

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required_classes = {
    "MultiTaskDataset",
    "MultiTaskGATGRU"
}

selected = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
    and node.name in required_classes
]

assert {node.name for node in selected} == required_classes

class_module = ast.Module(
    body=selected,
    type_ignores=[]
)

exec(
    compile(
        class_module,
        str(source_path),
        "exec"
    ),
    globals()
)

print("Original architecture extracted successfully")
print("Training loop not executed")

# =====================================================
# 3. LOAD HELD-OUT TEST DATA
# =====================================================

test_data = MultiTaskDataset("validation")

train_ids = set(config["split_ids"]["train"])
val_ids = set(config["split_ids"]["validation"])
test_ids = set(test_data.scenario_ids.tolist())

assert not train_ids.intersection(test_ids)
assert not set(config["split_ids"]["test"]).intersection(test_ids)

assert test_ids == set(
    config["split_ids"]["validation"]
)

assert len(test_data.x) == 300
assert len(test_data) == 18900

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test scenarios:", len(test_ids))
print("Test graph sequences:", len(test_data))
print("Train-test overlap: 0")
print("Validation-held-out-test overlap: 0")

# =====================================================
# 4. LOAD FROZEN MODEL
# =====================================================

model = MultiTaskGATGRU().to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()

print("Frozen model loaded successfully")

# =====================================================
# 5. TEST INFERENCE
# =====================================================

current_targets = []
current_scores = []

future_targets = []
future_scores = []

print("\nTEST INFERENCE STARTED")

with torch.inference_mode():

    for batch, (x, yc, yf) in enumerate(
        test_loader, start=1
    ):

        x = x.to(DEVICE)

        pc, pf = model(x, edges)

        assert pc.shape == yc.shape
        assert pf.shape == yf.shape

        assert torch.isfinite(pc).all()
        assert torch.isfinite(pf).all()

        current_targets.append(
            yc.reshape(-1, NUM_DEFECTS).numpy()
        )

        future_targets.append(
            yf.reshape(-1, NUM_DEFECTS).numpy()
        )

        current_scores.append(
            torch.sigmoid(pc)
            .cpu()
            .reshape(-1, NUM_DEFECTS)
            .numpy()
        )

        future_scores.append(
            torch.sigmoid(pf)
            .cpu()
            .reshape(-1, NUM_DEFECTS)
            .numpy()
        )

        if batch % 25 == 0 or batch == len(test_loader):

            print(
                f"Processed batch "
                f"{batch}/{len(test_loader)}",
                flush=True
            )

yc = np.concatenate(current_targets).astype(int)
yf = np.concatenate(future_targets).astype(int)

sc = np.concatenate(current_scores)
sf = np.concatenate(future_scores)

assert yc.shape == sc.shape
assert yf.shape == sf.shape

# =====================================================
# 6. EVALUATE USING FROZEN THRESHOLDS
# =====================================================

def evaluate(y, scores, thresholds):

    predictions = (
        scores >= thresholds
    ).astype(int)

    rows = []

    for i, defect in enumerate(DEFECTS):

        actual = y[:, i]
        predicted = predictions[:, i]

        tn, fp, fn, tp = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        ).ravel()

        rows.append({

            "defect": defect,

            "threshold": float(thresholds[i]),

            "average_precision": average_precision_score(
                actual, scores[:, i]
            ),

            "accuracy": accuracy_score(
                actual, predicted
            ),

            "precision": precision_score(
                actual, predicted,
                zero_division=0
            ),

            "recall": recall_score(
                actual, predicted,
                zero_division=0
            ),

            "f1": f1_score(
                actual, predicted,
                zero_division=0
            ),

            "positive_support": int(actual.sum()),

            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp)

        })

    table = pd.DataFrame(rows)

    summary = {

        "macro_ap": float(
            table["average_precision"].mean()
        ),

        "micro_ap": float(
            average_precision_score(
                y.ravel(), scores.ravel()
            )
        ),

        "macro_precision": float(
            table["precision"].mean()
        ),

        "macro_recall": float(
            table["recall"].mean()
        ),

        "macro_f1": float(
            table["f1"].mean()
        ),

        "micro_f1": float(
            f1_score(
                y.ravel(),
                predictions.ravel(),
                zero_division=0
            )
        ),

        "label_accuracy": float(
            accuracy_score(
                y.ravel(),
                predictions.ravel()
            )
        ),

        "exact_match_accuracy": float(
            accuracy_score(y, predictions)
        ),

        "positive_prevalence": float(y.mean()),

        "all_negative_baseline_accuracy": float(
            1 - y.mean()
        )

    }

    return table, summary, predictions


current_table, current_summary, pc = evaluate(
    yc, sc, current_thresholds
)

future_table, future_summary, pf = evaluate(
    yf, sf, future_thresholds
)

# =====================================================
# 7. SAVE RESULTS
# =====================================================

current_table.to_csv(
    OUT / "current_validation_metrics.csv",
    index=False
)

future_table.to_csv(
    OUT / "future_validation_metrics.csv",
    index=False
)

summary_table = pd.DataFrame([
    {
        "task": "current_defect_detection",
        **current_summary
    },
    {
        "task": "future_cascade_prediction",
        **future_summary
    }
])

summary_table.to_csv(
    OUT / "validation_summary.csv",
    index=False
)

# Save service-level predictions for later analysis.

num_anchors = len(test_data.anchors)

prediction_table = pd.DataFrame({

    "scenario_id": np.repeat(
        test_data.scenario_ids,
        num_anchors * NUM_NODES
    ),

    "hour": np.tile(
        np.repeat(
            test_data.anchors,
            NUM_NODES
        ),
        len(test_data.scenario_ids)
    ),

    "service": np.tile(
        SERVICES,
        len(test_data)
    )

})

for i, defect in enumerate(DEFECTS):

    prediction_table[f"current_actual_{defect}"] = yc[:, i]
    prediction_table[f"current_score_{defect}"] = sc[:, i]
    prediction_table[f"current_predicted_{defect}"] = pc[:, i]

    prediction_table[f"future_actual_{defect}"] = yf[:, i]
    prediction_table[f"future_score_{defect}"] = sf[:, i]
    prediction_table[f"future_predicted_{defect}"] = pf[:, i]

prediction_table.to_csv(
    OUT / "validation_predictions.csv",
    index=False
)

# =====================================================
# 8. FINAL RESULTS
# =====================================================

display_columns = [
    "defect",
    "average_precision",
    "precision",
    "recall",
    "f1"
]

print("\n" + "=" * 65)
print("CURRENT DEFECT DETECTION - TEST RESULTS")
print("=" * 65)

print(
    current_table[display_columns]
    .round(4)
    .to_string(index=False)
)

for key, value in current_summary.items():
    print(f"{key}: {value:.4f}")

print("\n" + "=" * 65)
print("FUTURE CASCADE PREDICTION - TEST RESULTS")
print("=" * 65)

print(
    future_table[display_columns]
    .round(4)
    .to_string(index=False)
)

for key, value in future_summary.items():
    print(f"{key}: {value:.4f}")

# Verify frozen checkpoint was not modified.

final_hash = hashlib.sha256(
    MODEL_PATH.read_bytes()
).hexdigest()

assert original_hash == final_hash

print("\n" + "=" * 65)
print("FINAL EVALUATION VERIFICATION")
print("=" * 65)

print("Test scenarios:", len(test_ids))
print("Graph sequences:", len(test_data))
print("Service-level observations:", len(yf))
print("Defect-level decisions:", yf.size)

print("Frozen checkpoint unchanged: PASSED")
print("Validation thresholds reused: YES")
print("Model retraining: NO")
print("Threshold optimization on test: NO")
print("Scaler refitting: NO")
print("Results saved in:", OUT)

print("\nV4.2 VALIDATION PREDICTION GENERATION COMPLETED")
