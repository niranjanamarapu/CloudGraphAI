import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

MODEL_DIR = Path("experiments/v3_frozen")
OUTPUT_DIR = Path("experiments/independent_test")

KEYS = ["scenario_id", "hour", "service"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==================================================
# LOAD FROZEN MODEL CONFIGURATION
# ==================================================

checkpoint = torch.load(
    MODEL_DIR / "gnn_v3_model.pth",
    map_location=DEVICE,
    weights_only=True
)

features = checkpoint["features"]
services = checkpoint["services"]
threshold = checkpoint["threshold"]

scaler = joblib.load(
    MODEL_DIR / "gnn_v3_scaler.pkl"
)

print("Using device:", DEVICE)
print("Input features:", len(features))
print("Frozen threshold:", threshold)

# ==================================================
# ORIGINAL GNN V3 ARCHITECTURE
# ==================================================

class CloudGNNV3(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        hidden = 64

        self.input_projection = nn.Linear(
            input_dim, hidden
        )

        self.gat1 = GATv2Conv(
            hidden,
            16,
            heads=4,
            concat=True,
            dropout=0.15
        )

        self.gat2 = GATv2Conv(
            hidden,
            16,
            heads=4,
            concat=True,
            dropout=0.15
        )

        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)

        self.dropout = nn.Dropout(0.20)

        self.classifier = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1)
        )

    def forward(self, x, edge_index):

        x = F.relu(
            self.input_projection(x)
        )

        residual = x

        x = self.gat1(x, edge_index)
        x = self.norm1(x + residual)
        x = self.dropout(F.relu(x))

        residual = x

        x = self.gat2(x, edge_index)
        x = self.norm2(x + residual)
        x = self.dropout(F.relu(x))

        return self.classifier(x).squeeze(-1)


model = CloudGNNV3(
    len(features)
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Frozen GNN loaded successfully.")

# ==================================================
# LOAD INDEPENDENT DATASET
# ==================================================

df = pd.read_csv(
    OUTPUT_DIR / "enhanced_test.csv",
    low_memory=False
)

assert not df.duplicated(KEYS).any()

missing = [
    f for f in features
    if f not in df.columns
]

if missing:
    raise ValueError(
        f"Missing features: {missing}"
    )

assert np.isfinite(
    df[features].to_numpy(dtype=float)
).all()

print("Independent records:", len(df))
print("Independent scenarios:",
      df["scenario_id"].nunique())

# ==================================================
# APPLY ORIGINAL TRAINED SCALER
# ==================================================

scaled = df.copy()

scaled[features] = scaler.transform(
    df[features]
)

# ==================================================
# CLOUD DEPENDENCY GRAPH
# ==================================================

edges = [
    ("Database", "Application_Server"),
    ("Cache", "Application_Server"),
    ("Storage", "Application_Server"),
    ("Application_Server", "API_Gateway")
]

edge_index = torch.tensor(
    [
        [services.index(a) for a, b in edges],
        [services.index(b) for a, b in edges]
    ],
    dtype=torch.long
)

# ==================================================
# CREATE INDEPENDENT CLOUD GRAPHS
# ==================================================

graphs = []
metadata = []

for (scenario, hour), group in scaled.groupby(
    ["scenario_id", "hour"],
    sort=True
):

    group = group.set_index("service")

    if (
        len(group) != len(services)
        or set(group.index) != set(services)
    ):
        raise ValueError(
            f"Incomplete graph: {scenario}, {hour}"
        )

    group = group.loc[services]

    x = torch.tensor(
        group[features].to_numpy(),
        dtype=torch.float32
    )

    graphs.append(
        Data(
            x=x,
            edge_index=edge_index.clone()
        )
    )

    for service in services:

        metadata.append({
            "scenario_id": scenario,
            "hour": hour,
            "service": service
        })

loader = DataLoader(
    graphs,
    batch_size=128,
    shuffle=False
)

print("Independent graphs:", len(graphs))

# ==================================================
# FROZEN GNN INFERENCE
# ==================================================

scores = []

print("\nRunning independent GNN predictions...")

with torch.no_grad():

    for batch in loader:

        batch = batch.to(DEVICE)

        logits = model(
            batch.x,
            batch.edge_index
        )

        batch_scores = torch.sigmoid(logits)

        scores.extend(
            batch_scores.cpu().numpy()
        )

output = pd.DataFrame(metadata)

output["gnn_score"] = np.asarray(scores)

output["gnn_prediction"] = (
    output["gnn_score"] >= threshold
).astype(int)

# ==================================================
# LOAD ANOMALY DETECTOR PREDICTIONS
# ==================================================

detector = pd.read_csv(
    OUTPUT_DIR / "detector_predictions.csv"
)

output = output.merge(
    detector[
        KEYS + ["predicted_anomaly"]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert output["predicted_anomaly"].notna().all()

# ==================================================
# OPERATIONAL CASCADE WARNINGS
# ==================================================

output["operational_warning"] = (
    (output["gnn_prediction"] == 1)
    &
    (output["predicted_anomaly"] == 0)
).astype(int)

# Attach actual labels only for evaluation

output = output.merge(
    df[
        KEYS + [
            "anomaly",
            "future_cascade_risk"
        ]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert len(output) == len(df)

assert output[
    ["anomaly", "future_cascade_risk"]
].notna().all().all()

normal = output[
    output["anomaly"] == 0
].copy()

# ==================================================
# PERFORMANCE EVALUATION
# ==================================================

def evaluate(name, actual, predicted):

    result = {
        "model": name,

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

        "f1_score": f1_score(
            actual, predicted,
            zero_division=0
        )
    }

    print("\n" + name.upper())
    print("=" * 50)

    for key, value in result.items():

        if key != "model":
            print(
                f"{key}: {value * 100:.2f}%"
            )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )
    )

    return result


gnn_results = evaluate(
    "GNN V3 Independent",
    normal["future_cascade_risk"],
    normal["gnn_prediction"]
)

gnn_results["average_precision"] = (
    average_precision_score(
        normal["future_cascade_risk"],
        normal["gnn_score"]
    )
)

print(
    "Average precision:",
    round(
        gnn_results["average_precision"] * 100,
        2
    ),
    "%"
)

operational_results = evaluate(
    "Operational GNN V3 Independent",
    output["future_cascade_risk"],
    output["operational_warning"]
)

normal_results = evaluate(
    "Operational GNN V3 Normal Subset",
    normal["future_cascade_risk"],
    normal["operational_warning"]
)

# ==================================================
# CASCADE WARNING ANALYSIS
# ==================================================

actual_risks = (
    output["future_cascade_risk"] == 1
)

detected = (
    actual_risks
    &
    (output["operational_warning"] == 1)
)

lost_warnings = (
    actual_risks
    &
    (output["gnn_prediction"] == 1)
    &
    (output["predicted_anomaly"] == 1)
)

print("\nCASCADE WARNING ANALYSIS")
print("=" * 50)

print(
    "Actual cascade-risk samples:",
    int(actual_risks.sum())
)

print(
    "Successfully predicted:",
    int(detected.sum())
)

print(
    "Missed cascade-risk samples:",
    int(actual_risks.sum() - detected.sum())
)

print(
    "Correct GNN warnings suppressed:",
    int(lost_warnings.sum())
)

# ==================================================
# SAVE INDEPENDENT RESULTS
# ==================================================

results = pd.DataFrame([
    gnn_results,
    operational_results,
    normal_results
])

results.to_csv(
    OUTPUT_DIR / "gnn_independent_results.csv",
    index=False
)

output.to_csv(
    OUTPUT_DIR / "gnn_independent_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: MODEL PERFORMANCE
# ==================================================

metrics = [
    "precision",
    "recall",
    "f1_score"
]

plot_data = results.set_index(
    "model"
)[metrics] * 100

ax = plot_data.T.plot(
    kind="bar",
    figsize=(11, 6),
    rot=0
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.1f",
        padding=3
    )

plt.ylim(0, 115)
plt.ylabel("Performance (%)")

plt.title(
    "CloudGraph AI - Independent GNN Performance"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gnn_independent_performance.png",
    dpi=300
)

# ==================================================
# GRAPH 2: CONFUSION MATRICES
# ==================================================

for name, frame, prediction in [
    (
        "Standalone GNN",
        normal,
        "gnn_prediction"
    ),
    (
        "Operational GNN",
        output,
        "operational_warning"
    )
]:

    cm = confusion_matrix(
        frame["future_cascade_risk"],
        frame[prediction],
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Risk",
            "Cascade Risk"
        ]
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d"
    )

    ax.set_title(
        name + " - Independent Test"
    )

    plt.tight_layout()

    filename = (
        name.lower().replace(" ", "_")
        + "_independent_confusion.png"
    )

    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=300
    )

# ==================================================
# GRAPH 3: VALIDATION VS INDEPENDENT
# ==================================================

validation = pd.read_csv(
    MODEL_DIR / "gnn_v3_results.csv"
)

comparison = pd.DataFrame({
    "Component": [
        "Standalone GNN",
        "Operational GNN",
        "Operational Normal Subset"
    ],

    "Validation": (
        validation["f1_score"].to_numpy()
        * 100
    ),

    "Independent Test": (
        results["f1_score"].to_numpy()
        * 100
    )
})

ax = comparison.set_index(
    "Component"
).plot(
    kind="bar",
    figsize=(11, 6),
    rot=0
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.2f",
        padding=3
    )

plt.ylim(0, 110)
plt.ylabel("F1-score (%)")

plt.title(
    "GNN V3 - Validation vs Independent Test"
)

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "gnn_independent_comparison.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll independent GNN results saved.")
print("Output folder:", OUTPUT_DIR)

print("\nModels retrained: No")
print("New scaler fitted: No")
print("Thresholds modified: No")

print(
    "\nINDEPENDENT GNN TEST COMPLETED!"
)

plt.show()