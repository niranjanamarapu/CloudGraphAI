
import copy
import random
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay
)

# ==================================================
# CONFIGURATION
# ==================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# ==================================================
# LOAD DATASETS
# ==================================================

train = pd.read_csv(
    "data/realistic_train_enhanced.csv"
)

validation = pd.read_csv(
    "data/realistic_validation_enhanced.csv"
)

config = joblib.load(
    "data/realistic_feature_config.pkl"
)

features = config["features"]
services = config["services"]

target = "future_cascade_risk"

print("Total input features:", len(features))

# ==================================================
# CLOUD DEPENDENCY GRAPH
# ==================================================

edges = []

for service, parents in config["upstream"].items():

    for parent in parents:

        edges.append([
            services.index(parent),
            services.index(service)
        ])

edge_index = torch.tensor(
    edges,
    dtype=torch.long
).t().contiguous()

print("Cloud services:", services)
print("Graph edges:", edge_index)

# ==================================================
# FEATURE SCALING
# ==================================================

numeric_features = [
    feature for feature in features
    if not feature.startswith("service_")
]

scaler = StandardScaler()

for frame in [train, validation]:

    frame[numeric_features] = (
        frame[numeric_features].astype(float)
    )

train[numeric_features] = (
    scaler.fit_transform(
        train[numeric_features]
    )
)

validation[numeric_features] = (
    scaler.transform(
        validation[numeric_features]
    )
)

# ==================================================
# GRAPH CONSTRUCTION
# ==================================================

def create_graphs(df):

    graphs = []

    for (scenario, hour), group in df.groupby(
        ["scenario_id", "hour"]
    ):

        if (
            len(group) != len(services)
            or set(group["service"]) != set(services)
        ):

            raise ValueError(
                f"Incomplete graph: {scenario}, {hour}"
            )

        group = (
            group.set_index("service")
            .loc[services]
            .reset_index()
        )

        x = torch.tensor(
            group[features].to_numpy(
                dtype=np.float32
            ),
            dtype=torch.float32
        )

        y = torch.tensor(
            group[target].to_numpy(),
            dtype=torch.float32
        )

        mask = torch.tensor(
            group["anomaly"].to_numpy() == 0,
            dtype=torch.bool
        )

        graphs.append(
            Data(
                x=x,
                edge_index=edge_index,
                y=y,
                mask=mask
            )
        )

    return graphs


train_graphs = create_graphs(train)
val_graphs = create_graphs(validation)

print("\nTraining graphs:", len(train_graphs))
print("Validation graphs:", len(val_graphs))

train_loader = DataLoader(
    train_graphs,
    batch_size=128,
    shuffle=True
)

val_loader = DataLoader(
    val_graphs,
    batch_size=128,
    shuffle=False
)

# ==================================================
# GNN V2 ARCHITECTURE
# ==================================================

class RealisticGNN(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.conv1 = GCNConv(input_dim, 64)
        self.conv2 = GCNConv(64, 64)

        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)

        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

        self.dropout = nn.Dropout(0.25)

    def forward(self, x, edge_index):

        h1 = self.conv1(x, edge_index)
        h1 = self.norm1(h1)
        h1 = F.relu(h1)

        h2 = self.conv2(
            self.dropout(h1),
            edge_index
        )

        h2 = self.norm2(h2)

        # Residual connection
        h2 = F.relu(h2 + h1)

        h2 = self.dropout(h2)

        output = self.fc1(h2)
        output = F.relu(output)
        output = self.dropout(output)

        output = self.fc2(output)

        return output.squeeze(-1)


model = RealisticGNN(
    len(features)
).to(device)

# ==================================================
# CLASS IMBALANCE HANDLING
# ==================================================

all_labels = torch.cat([
    graph.y[graph.mask]
    for graph in train_graphs
])

positive = (all_labels == 1).sum().item()
negative = (all_labels == 0).sum().item()

if positive == 0 or negative == 0:

    raise ValueError(
        "Training requires both target classes."
    )

pos_weight = negative / positive

print("\nPositive training samples:", positive)
print("Negative training samples:", negative)
print("Positive class weight:", pos_weight)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device
    )
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

# ==================================================
# VALIDATION FUNCTION
# ==================================================

def evaluate(loader):

    model.eval()

    scores = []
    labels = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(device)

            logits = model(
                batch.x,
                batch.edge_index
            )

            risk_scores = torch.sigmoid(
                logits[batch.mask]
            )

            scores.extend(
                risk_scores.cpu().numpy()
            )

            labels.extend(
                batch.y[batch.mask].cpu().numpy()
            )

    return (
        np.asarray(labels, dtype=int),
        np.asarray(scores)
    )


# ==================================================
# THRESHOLD OPTIMIZATION
# ==================================================

thresholds = np.arange(
    0.01, 1.0, 0.01
)


def optimize_threshold(labels, scores):

    f1_values = []

    for threshold in thresholds:

        predictions = (
            scores >= threshold
        ).astype(int)

        score = f1_score(
            labels,
            predictions,
            zero_division=0
        )

        f1_values.append(score)

    best_index = int(
        np.argmax(f1_values)
    )

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index]),
        f1_values
    )


# ==================================================
# MODEL TRAINING
# ==================================================

epochs = 100
patience = 15

best_val_ap = -1
best_state = None
best_epoch = 0
wait = 0

train_losses = []
val_f1_scores = []
val_ap_scores = []

print("\nTRAINING GNN V2...\n")

for epoch in range(1, epochs + 1):

    model.train()

    total_loss = 0
    total_samples = 0

    for batch in train_loader:

        batch = batch.to(device)

        if batch.mask.sum().item() == 0:
            continue

        optimizer.zero_grad()

        logits = model(
            batch.x,
            batch.edge_index
        )

        loss = criterion(
            logits[batch.mask],
            batch.y[batch.mask]
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0
        )

        optimizer.step()

        count = batch.mask.sum().item()

        total_loss += loss.item() * count
        total_samples += count

    avg_loss = total_loss / max(
        total_samples, 1
    )

    val_labels, val_scores = evaluate(
        val_loader
    )

    threshold, val_f1, _ = (
        optimize_threshold(
            val_labels,
            val_scores
        )
    )

    val_ap = average_precision_score(
        val_labels,
        val_scores
    )

    train_losses.append(avg_loss)
    val_f1_scores.append(val_f1)
    val_ap_scores.append(val_ap)

    print(
        f"Epoch {epoch:03d} | "
        f"Loss: {avg_loss:.4f} | "
        f"Val F1: {val_f1:.4f} | "
        f"Val AP: {val_ap:.4f}"
    )

    if val_ap > best_val_ap:

        best_val_ap = val_ap

        best_state = copy.deepcopy(
            model.state_dict()
        )

        best_epoch = epoch
        wait = 0

    else:

        wait += 1

    if wait >= patience:

        print("\nEarly stopping activated.")
        break

# ==================================================
# RESTORE BEST MODEL
# ==================================================

model.load_state_dict(best_state)

val_labels, val_scores = evaluate(
    val_loader
)

best_threshold, best_f1, f1_values = (
    optimize_threshold(
        val_labels,
        val_scores
    )
)

y_pred = (
    val_scores >= best_threshold
).astype(int)

# ==================================================
# VALIDATION RESULTS
# ==================================================

accuracy = accuracy_score(
    val_labels, y_pred
)

precision = precision_score(
    val_labels,
    y_pred,
    zero_division=0
)

recall = recall_score(
    val_labels,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    val_labels,
    y_pred,
    zero_division=0
)

ap = average_precision_score(
    val_labels,
    val_scores
)

print("\nGNN V2 VALIDATION RESULTS")
print("=" * 45)

print("Best epoch:", best_epoch)

print(
    "Best threshold:",
    round(best_threshold, 2)
)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"Average Precision: {ap * 100:.2f}%")

cm = confusion_matrix(
    val_labels,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

# ==================================================
# SAVE GNN V2 MODEL
# ==================================================

torch.save(
    {
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in
            model.state_dict().items()
        },
        "threshold": best_threshold,
        "features": features,
        "numeric_features": numeric_features,
        "services": services,
        "edge_index": edge_index,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "input_dim": len(features),
        "hidden_dim": 64,
        "best_epoch": best_epoch,
        "target": target
    },
    "data/realistic_gnn_model.pth"
)

# ==================================================
# SAVE VALIDATION RESULTS
# ==================================================

results = pd.DataFrame([{
    "model": "GNN V2",
    "evaluation": "validation",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "average_precision": ap,
    "threshold": best_threshold
}])

results.to_csv(
    "data/realistic_gnn_validation_results.csv",
    index=False
)

# ==================================================
# GRAPH 1: CONFUSION MATRIX
# ==================================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No Cascade Risk",
        "Future Cascade Risk"
    ]
)

disp.plot(cmap="Blues")

plt.title("GNN V2 - Validation Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "data/realistic_gnn_confusion_matrix.png",
    dpi=300
)

# ==================================================
# GRAPH 2: TRAINING LOSS
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GNN V2 - Training Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_gnn_training_loss.png",
    dpi=300
)

# ==================================================
# GRAPH 3: VALIDATION PERFORMANCE
# ==================================================

plt.figure(figsize=(9, 5))

epoch_range = range(
    1, len(val_f1_scores) + 1
)

plt.plot(
    epoch_range,
    val_f1_scores,
    label="Validation F1"
)

plt.plot(
    epoch_range,
    val_ap_scores,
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
plt.title("GNN V2 - Validation Performance")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_gnn_validation.png",
    dpi=300
)

# ==================================================
# GRAPH 4: PRECISION-RECALL CURVE
# ==================================================

PrecisionRecallDisplay.from_predictions(
    val_labels,
    val_scores
)

plt.axhline(
    val_labels.mean(),
    linestyle="--",
    color="gray",
    label="Positive class prevalence"
)

plt.title("GNN V2 - Precision Recall")
plt.legend()
plt.tight_layout()

plt.savefig(
    "data/realistic_gnn_precision_recall.png",
    dpi=300
)

# ==================================================
# GRAPH 5: THRESHOLD OPTIMIZATION
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    thresholds,
    f1_values,
    label="Validation F1"
)

plt.axvline(
    best_threshold,
    color="red",
    linestyle="--",
    label="Selected threshold"
)

plt.xlabel("Classification Threshold")
plt.ylabel("F1-score")
plt.title("GNN V2 - Threshold Optimization")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "data/realistic_gnn_threshold.png",
    dpi=300
)

print("\nModel and validation results saved.")
print("Test dataset remains untouched.")
print("\nGNN V2 TRAINING COMPLETED!")

plt.show()
