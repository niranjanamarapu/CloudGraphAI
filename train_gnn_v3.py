
import os
import copy
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUTPUT_DIR = "experiments/v3"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 80
PATIENCE = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001

TARGET = "future_cascade_risk"

KEYS = ["scenario_id", "hour", "service"]

SERVICES = [
    "API_Gateway",
    "Application_Server",
    "Database",
    "Cache",
    "Storage"
]

EDGE_INDEX = torch.tensor(
    [
        [2, 3, 4, 1],
        [1, 1, 1, 0]
    ],
    dtype=torch.long
)

print("Using device:", DEVICE)

# ==================================================
# LOAD TRAINING AND VALIDATION DATA
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv",
    low_memory=False
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv",
    low_memory=False
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = config["features"]

print("Input features:", len(features))

print("Training records:", len(train))

print("Validation records:", len(validation))

# ==================================================
# DATA SAFETY CHECKS
# ==================================================

assert set(train["scenario_id"]).isdisjoint(
    set(validation["scenario_id"])
)

assert not train.duplicated(KEYS).any()
assert not validation.duplicated(KEYS).any()

for feature in features:

    forbidden = [
        "anomaly",
        "root_cause",
        "future",
        "next_",
        "fault_timing",
        "cascade_event",
        "scenario_id"
    ]

    if any(
        word in feature.lower()
        for word in forbidden
    ):

        raise ValueError(
            f"Potential label leakage: {feature}"
        )

assert np.isfinite(
    train[features].to_numpy(dtype=float)
).all()

assert np.isfinite(
    validation[features].to_numpy(dtype=float)
).all()

# ==================================================
# FEATURE NORMALIZATION
# ==================================================

scaler = StandardScaler()

train = train.copy()
validation = validation.copy()

train[features] = scaler.fit_transform(
    train[features]
)

validation[features] = scaler.transform(
    validation[features]
)

joblib.dump(
    scaler,
    f"{OUTPUT_DIR}/gnn_v3_scaler.pkl"
)

# ==================================================
# CONSTRUCT CLOUD GRAPHS
# ==================================================

def create_graphs(frame):

    graphs = []
    metadata = []

    for (scenario, hour), group in frame.groupby(
        ["scenario_id", "hour"],
        sort=True
    ):

        group = group.set_index("service")

        if set(group.index) != set(SERVICES):

            raise ValueError(
                f"Incomplete graph: {scenario}, {hour}"
            )

        group = group.loc[SERVICES]

        x = torch.tensor(
            group[features].to_numpy(),
            dtype=torch.float32
        )

        y = torch.tensor(
            group[TARGET].to_numpy(),
            dtype=torch.float32
        )

        # Ground truth is used only for the
        # training loss and evaluation subset.

        normal_mask = torch.tensor(
            group["anomaly"].to_numpy() == 0,
            dtype=torch.bool
        )

        graph = Data(
            x=x,
            edge_index=EDGE_INDEX.clone(),
            y=y,
            normal_mask=normal_mask
        )

        graphs.append(graph)

        for service in SERVICES:

            metadata.append({
                "scenario_id": scenario,
                "hour": hour,
                "service": service
            })

    return graphs, pd.DataFrame(metadata)


print("\nCreating cloud graphs...")

train_graphs, _ = create_graphs(train)

val_graphs, val_metadata = create_graphs(
    validation
)

print("Training graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))

train_loader = DataLoader(
    train_graphs,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# ==================================================
# GRAPH ATTENTION NETWORK V3
# ==================================================

class CloudGNNV3(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        hidden = 64

        self.input_projection = nn.Linear(
            input_dim,
            hidden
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

        x = self.norm1(
            x + residual
        )

        x = self.dropout(F.relu(x))

        residual = x

        x = self.gat2(x, edge_index)

        x = self.norm2(
            x + residual
        )

        x = self.dropout(F.relu(x))

        return self.classifier(x).squeeze(-1)


model = CloudGNNV3(
    len(features)
).to(DEVICE)

print("\nGNN V3 architecture:")
print(model)

# ==================================================
# HANDLE CLASS IMBALANCE
# ==================================================

normal_train = train[
    train["anomaly"] == 0
]

positive_count = int(
    normal_train[TARGET].sum()
)

negative_count = (
    len(normal_train) - positive_count
)

assert positive_count > 0
assert negative_count > 0

# Moderate positive weighting to avoid
# excessively aggressive positive predictions.

positive_weight = np.sqrt(
    negative_count / positive_count
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        positive_weight,
        dtype=torch.float32,
        device=DEVICE
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)

print("\nPositive samples:", positive_count)
print("Negative samples:", negative_count)
print("Positive class weight:", positive_weight)

# ==================================================
# VALIDATION PREDICTION FUNCTION
# ==================================================

def predict(loader):

    model.eval()

    scores = []
    labels = []
    masks = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(DEVICE)

            logits = model(
                batch.x,
                batch.edge_index
            )

            probabilities = torch.sigmoid(
                logits
            )

            scores.extend(
                probabilities.cpu().numpy()
            )

            labels.extend(
                batch.y.cpu().numpy()
            )

            masks.extend(
                batch.normal_mask.cpu().numpy()
            )

    return (
        np.asarray(scores),
        np.asarray(labels).astype(int),
        np.asarray(masks).astype(bool)
    )

# ==================================================
# TRAINING LOOP
# ==================================================

history = []

best_ap = -1
best_epoch = 0
best_state = None

epochs_without_improvement = 0

print("\nTRAINING GNN V3...")

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0
    total_nodes = 0

    for batch in train_loader:

        batch = batch.to(DEVICE)

        mask = batch.normal_mask

        if not mask.any():
            continue

        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index
        )

        loss = criterion(
            logits[mask],
            batch.y[mask]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=2.0
        )

        optimizer.step()

        count = int(mask.sum().item())

        total_loss += loss.item() * count
        total_nodes += count

    training_loss = (
        total_loss / max(total_nodes, 1)
    )

    scores, labels, masks = predict(
        val_loader
    )

    val_scores = scores[masks]
    val_labels = labels[masks]

    val_ap = average_precision_score(
        val_labels,
        val_scores
    )

    precision, recall, thresholds = (
        precision_recall_curve(
            val_labels,
            val_scores
        )
    )

    f1_values = (
        2 * precision * recall
        / np.maximum(
            precision + recall,
            1e-10
        )
    )

    val_f1 = float(f1_values.max())

    scheduler.step(val_ap)

    history.append({
        "epoch": epoch,
        "training_loss": training_loss,
        "validation_ap": val_ap,
        "validation_best_f1": val_f1
    })

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Loss: {training_loss:.4f} | "
        f"Val AP: {val_ap:.4f} | "
        f"Val F1: {val_f1:.4f}"
    )

    if val_ap > best_ap + 0.0001:

        best_ap = val_ap
        best_epoch = epoch

        best_state = copy.deepcopy(
            model.state_dict()
        )

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")

        break

# ==================================================
# RESTORE BEST MODEL
# ==================================================

model.load_state_dict(best_state)

print("\nBest epoch:", best_epoch)
print("Best validation AP:", best_ap)

# ==================================================
# OPTIMIZE CLASSIFICATION THRESHOLD
# ==================================================

scores, labels, masks = predict(
    val_loader
)

val_scores = scores[masks]
val_labels = labels[masks]

precision, recall, thresholds = (
    precision_recall_curve(
        val_labels,
        val_scores
    )
)

threshold_df = pd.DataFrame({
    "threshold": thresholds,
    "precision": precision[:-1],
    "recall": recall[:-1]
})

threshold_df["f1_score"] = (
    2
    * threshold_df["precision"]
    * threshold_df["recall"]
    / np.maximum(
        threshold_df["precision"]
        + threshold_df["recall"],
        1e-10
    )
)

best = threshold_df.sort_values(
    ["f1_score", "precision"],
    ascending=False
).iloc[0]

best_threshold = float(
    best["threshold"]
)

val_predictions = (
    val_scores >= best_threshold
).astype(int)

print(
    "\nSelected threshold:",
    best_threshold
)

# ==================================================
# FINAL VALIDATION METRICS
# ==================================================

def evaluate(name, actual, predicted):

    result = {
        "model": name,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "f1_score": f1_score(
            actual,
            predicted,
            zero_division=0
        )
    }

    print("\n" + name.upper())
    print("=" * 45)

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
    "GNN V3 Validation",
    val_labels,
    val_predictions
)

gnn_results["average_precision"] = (
    average_precision_score(
        val_labels,
        val_scores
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

# ==================================================
# COMBINE WITH ANOMALY DETECTOR V3
# ==================================================

all_predictions = val_metadata.copy()

all_predictions["gnn_v3_score"] = scores

all_predictions["gnn_v3_prediction"] = (
    scores >= best_threshold
).astype(int)

all_predictions["actual_cascade_risk"] = labels

all_predictions["actual_normal"] = masks

anomaly_predictions = pd.read_csv(
    f"{OUTPUT_DIR}/anomaly_validation_predictions.csv"
)

all_predictions = all_predictions.merge(
    anomaly_predictions[
        KEYS + ["v3_prediction"]
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

assert all_predictions[
    "v3_prediction"
].notna().all()

all_predictions["operational_warning"] = (
    (
        all_predictions["gnn_v3_prediction"] == 1
    )
    &
    (
        all_predictions["v3_prediction"] == 0
    )
).astype(int)

operational_results = evaluate(
    "Operational GNN V3 Validation",
    all_predictions["actual_cascade_risk"],
    all_predictions["operational_warning"]
)

normal_subset = all_predictions[
    all_predictions["actual_normal"]
]

normal_results = evaluate(
    "Operational GNN V3 Normal Subset",
    normal_subset["actual_cascade_risk"],
    normal_subset["operational_warning"]
)

# ==================================================
# SAVE MODEL AND RESULTS
# ==================================================

torch.save(
    {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in
            model.state_dict().items()
        },

        "features": features,
        "services": SERVICES,
        "threshold": best_threshold,
        "best_epoch": best_epoch,
        "input_dim": len(features),
        "architecture": "GATv2_residual"
    },

    f"{OUTPUT_DIR}/gnn_v3_model.pth"
)

results = pd.DataFrame([
    gnn_results,
    operational_results,
    normal_results
])

results.to_csv(
    f"{OUTPUT_DIR}/gnn_v3_results.csv",
    index=False
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    f"{OUTPUT_DIR}/gnn_v3_history.csv",
    index=False
)

threshold_df.to_csv(
    f"{OUTPUT_DIR}/gnn_v3_thresholds.csv",
    index=False
)

all_predictions.to_csv(
    f"{OUTPUT_DIR}/gnn_v3_validation_predictions.csv",
    index=False
)

# ==================================================
# GRAPH 1: TRAINING LOSS
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history_df["epoch"],
    history_df["training_loss"],
    label="Training loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GNN V3 - Training Loss")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gnn_v3_training_loss.png",
    dpi=300
)

# ==================================================
# GRAPH 2: VALIDATION PERFORMANCE
# ==================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history_df["epoch"],
    history_df["validation_best_f1"],
    label="Validation F1"
)

plt.plot(
    history_df["epoch"],
    history_df["validation_ap"],
    label="Validation Average Precision"
)

plt.axvline(
    best_epoch,
    color="red",
    linestyle="--",
    label="Selected epoch"
)

plt.xlabel("Epoch")
plt.ylabel("Score")
plt.title("GNN V3 - Validation Performance")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gnn_v3_validation.png",
    dpi=300
)

# ==================================================
# GRAPH 3: CONFUSION MATRICES
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

for ax, actual, predicted, title in [

    (
        axes[0],
        val_labels,
        val_predictions,
        "GNN V3 - Normal Subset"
    ),

    (
        axes[1],
        all_predictions["actual_cascade_risk"],
        all_predictions["operational_warning"],
        "GNN V3 - Operational"
    )
]:

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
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
        colorbar=False
    )

    ax.set_title(title)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gnn_v3_confusion.png",
    dpi=300
)

# ==================================================
# GRAPH 4: PRECISION RECALL CURVE
# ==================================================

precision, recall, _ = (
    precision_recall_curve(
        val_labels,
        val_scores
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"GNN V3 (AP={best_ap:.3f})"
)

plt.axhline(
    val_labels.mean(),
    color="gray",
    linestyle="--",
    label="Positive class prevalence"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("GNN V3 - Precision Recall")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gnn_v3_precision_recall.png",
    dpi=300
)

# ==================================================
# GRAPH 5: THRESHOLD OPTIMIZATION
# ==================================================

plt.figure(figsize=(10, 5))

for metric in [
    "precision",
    "recall",
    "f1_score"
]:

    plt.plot(
        threshold_df["threshold"],
        threshold_df[metric],
        label=metric
    )

plt.axvline(
    best_threshold,
    color="red",
    linestyle="--",
    label="Selected threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("GNN V3 - Threshold Optimization")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/gnn_v3_threshold.png",
    dpi=300
)

# ==================================================
# FINAL OUTPUT
# ==================================================

print("\nAll V3 results saved successfully.")

print("Output directory:", OUTPUT_DIR)

print("Original V2 model remains unchanged.")

print("Test dataset has not been accessed.")

print("\nGNN V3 TRAINING COMPLETED!")

plt.show()
