from pathlib import Path
import ast
import json
import time

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA = Path("data/v43/dynamic")
MODEL = Path("experiments/v43/dynamic")
OUT = Path("experiments/v43/dynamic_test")

OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (DATA / "config.json").read_text()
)

metadata = json.loads(
    (DATA / "scenarios.json").read_text()
)

WINDOW = config["window"]
INPUT_DIM = config["input_dim"]

HIDDEN = 32
HEADS = 4
DROPOUT = 0.15

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ==========================================
# 2. REUSE TRAINED ARCHITECTURE
# ==========================================

# Extract only model and metric definitions.
# Do not execute the training script.

source = Path(
    "train_dynamic_v43.py"
).read_text(encoding="utf-8-sig")

tree = ast.parse(source)

for node in tree.body:

    if isinstance(
        node, (ast.ClassDef, ast.FunctionDef)
    ) and node.name in [
        "DynamicGATGRU", "metrics"
    ]:

        module = ast.Module(
            body=[node],
            type_ignores=[]
        )

        exec(
            compile(module, "<model>", "exec"),
            globals()
        )

model = DynamicGATGRU().to(DEVICE)

checkpoint = torch.load(
    MODEL / "best_model.pth",
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

with np.load(
    MODEL / "normalization.npz"
) as norm:

    mean = norm["mean"]
    std = norm["std"]

current_thresholds = checkpoint[
    "current_thresholds"
]

future_thresholds = checkpoint[
    "future_thresholds"
]

# ==========================================
# 3. VERIFY INDEPENDENT SCENARIOS
# ==========================================

train_ids = {
    s["scenario_id"] for s in metadata
    if s["split"] == "train"
}

val_ids = {
    s["scenario_id"] for s in metadata
    if s["split"] == "validation"
}

test_meta = [
    s for s in metadata
    if s["split"] == "test"
]

test_ids = {
    s["scenario_id"] for s in test_meta
}

assert not train_ids & test_ids
assert not val_ids & test_ids

assert len(test_ids) == config["splits"]["test"]

train_sizes = {
    s["services"] for s in metadata
    if s["split"] == "train"
}

train_topologies = {
    s["topology"] for s in metadata
    if s["split"] == "train"
}

print("=" * 65)
print("CLOUDGRAPH AI V4.3 - INDEPENDENT TEST")
print("=" * 65)

print("Test scenarios:", len(test_ids))
print("Train-test overlap: 0")
print("Validation-test overlap: 0")
print("Frozen checkpoint epoch:", checkpoint["epoch"])
print("Thresholds: frozen")
print("Normalization: frozen")

# ==========================================
# 4. INDEPENDENT INFERENCE
# ==========================================

records = []

with torch.inference_mode():

    for index, info in enumerate(test_meta):

        sid = info["scenario_id"]

        path = (
            DATA / "test"
            / f"scenario_{sid}.npz"
        )

        with np.load(path) as d:

            x = d["x"].astype(np.float32)
            edges = d["edge_index"]
            current = d["current"]
            future = d["future"]
            anchors = d["anchors"]

        x[..., :8] = (
            x[..., :8] - mean
        ) / std

        assert np.isfinite(x).all()

        graphs = []

        for j, hour in enumerate(anchors):

            sequence = x[
                hour - WINDOW + 1:hour + 1
            ].transpose(1, 0, 2).copy()

            graphs.append(Data(
                x=torch.from_numpy(sequence),
                edge_index=torch.from_numpy(
                    edges
                ).long(),
                yc=torch.from_numpy(
                    current[j]
                ).float(),
                yf=torch.from_numpy(
                    future[j]
                ).float()
            ))

        loader = DataLoader(
            graphs,
            batch_size=16,
            shuffle=False
        )

        yc, yf, pc, pf = [], [], [], []
        elapsed = 0.0

        for batch in loader:

            batch = batch.to(DEVICE)

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            c, f = model(
                batch.x,
                batch.edge_index
            )

            if DEVICE.type == "cuda":
                torch.cuda.synchronize()

            elapsed += (
                time.perf_counter() - start
            )

            yc.append(batch.yc.cpu().numpy())
            yf.append(batch.yf.cpu().numpy())

            pc.append(
                torch.sigmoid(c).cpu().numpy()
            )

            pf.append(
                torch.sigmoid(f).cpu().numpy()
            )

        records.append({
            "scenario_id": sid,
            "services": info["services"],
            "topology": info["topology"],
            "unseen_topology": (
                info["topology"]
                not in train_topologies
            ),
            "unseen_size": (
                info["services"]
                not in train_sizes
            ),
            "graphs": len(graphs),
            "seconds": elapsed,
            "yc": np.concatenate(yc),
            "yf": np.concatenate(yf),
            "pc": np.concatenate(pc),
            "pf": np.concatenate(pf)
        })

        if (index + 1) % 10 == 0:

            print(
                f"Evaluated {index + 1}"
                f"/{len(test_meta)} scenarios",
                flush=True
            )

# ==========================================
# 5. GROUPED EVALUATION
# ==========================================

def summarize(name, subset):

    if not subset:
        return None

    yc = np.concatenate([
        r["yc"] for r in subset
    ])

    yf = np.concatenate([
        r["yf"] for r in subset
    ])

    pc = np.concatenate([
        r["pc"] for r in subset
    ])

    pf = np.concatenate([
        r["pf"] for r in subset
    ])

    current = metrics(
        yc, pc, current_thresholds
    )

    future = metrics(
        yf, pf, future_thresholds
    )

    graphs = sum(
        r["graphs"] for r in subset
    )

    seconds = sum(
        r["seconds"] for r in subset
    )

    row = {
        "group": name,
        "scenarios": len(subset),
        "graphs": graphs,
        "service_observations": len(yc),
        "current_positive_labels": int(yc.sum()),
        "future_positive_labels": int(yf.sum()),
        "mean_forward_ms_per_graph":
            1000 * seconds / graphs,
        "current_negative_baseline":
            float(1 - yc.mean()),
        "future_negative_baseline":
            float(1 - yf.mean())
    }

    for task, result in [
        ("current", current),
        ("future", future)
    ]:

        for key, value in result.items():

            if key != "thresholds":

                row[f"{task}_{key}"] = value

    return row


overall = summarize("ALL_TEST", records)

topology_rows = []

for topology in sorted({
    r["topology"] for r in records
}):

    topology_rows.append(
        summarize(
            topology,
            [
                r for r in records
                if r["topology"] == topology
            ]
        )
    )

size_rows = []

for low, high in [
    (5, 10),
    (11, 20),
    (21, 50),
    (51, 75),
    (76, 100)
]:

    row = summarize(
        f"{low}-{high}",
        [
            r for r in records
            if low <= r["services"] <= high
        ]
    )

    if row is not None:
        size_rows.append(row)

generalization_rows = []

for field in [
    "unseen_topology",
    "unseen_size"
]:

    row = summarize(
        field,
        [r for r in records if r[field]]
    )

    if row is not None:
        generalization_rows.append(row)

# ==========================================
# 6. SAVE RESULTS
# ==========================================

pd.DataFrame([overall]).to_csv(
    OUT / "overall_test_metrics.csv",
    index=False
)

pd.DataFrame(topology_rows).to_csv(
    OUT / "topology_comparison.csv",
    index=False
)

pd.DataFrame(size_rows).to_csv(
    OUT / "scalability_comparison.csv",
    index=False
)

pd.DataFrame(generalization_rows).to_csv(
    OUT / "generalization_comparison.csv",
    index=False
)

(OUT / "test_summary.json").write_text(
    json.dumps(overall, indent=2)
)

# ==========================================
# 7. FINAL RESULTS
# ==========================================

print("\n" + "=" * 65)
print("FINAL INDEPENDENT TEST RESULTS")
print("=" * 65)

for key, value in overall.items():

    if isinstance(value, float):
        value = round(value, 4)

    print(key, ":", value)

columns = [
    "group",
    "scenarios",
    "current_f1",
    "future_f1",
    "future_ap",
    "mean_forward_ms_per_graph"
]

print("\nTOPOLOGY COMPARISON")

print(
    pd.DataFrame(topology_rows)[columns]
    .round(4).to_string(index=False)
)

print("\nSCALABILITY COMPARISON")

print(
    pd.DataFrame(size_rows)[columns]
    .round(4).to_string(index=False)
)

print("\nGENERALIZATION COMPARISON")

if generalization_rows:

    print(
        pd.DataFrame(generalization_rows)[columns]
        .round(4).to_string(index=False)
    )

else:

    print("No unseen groups available")

print("\nNo retraining performed")
print("No threshold optimization performed")
print("No normalization refitting performed")
print("Results saved:", OUT)
print("INDEPENDENT EVALUATION COMPLETED")